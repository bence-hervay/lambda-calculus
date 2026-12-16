//! A journal read back from its bytes, every place in it checked against
//! the table it refers into and every value against its digest, so that
//! what is read is a journal its accessors and its unpacker can trust.

use std::cell::Cell;
use std::collections::HashMap;
use std::num::NonZeroU32;

use lambda_library::evaluation::{ComponentIdentity, Descents, HeldName, Passing, Passings, Stage};
use lambda_library::number::Natural;
use lambda_syntax::blc::{self, Bits};
use lambda_syntax::graph::{self, ByteLimit};
use lambda_term::{Digester, TermDigest, TermStore};

use super::super::entry::{
    Argument, Arguments, ComponentId, Cost, DefinitionId, Entry, EntryIndex, KeptId, NameId, Source,
};
use super::super::value::{
    Form, PACKED_FORMATS, Packed, PackedFloats, PackedSigned, StoredValue, ValueId, Values, Written,
};
use super::super::{Journal, KeptHistory, ReplayDepth};
use super::bytes::Reader;
use super::error::JournalFileError;
use super::{MAGIC, VERSION, interned};
use crate::model::{Position, TokenId};
use crate::run::inputs::{Chosen, RunInput};

/// The journal written as `bytes`.
pub(super) fn read(bytes: &[u8]) -> Result<Journal, JournalFileError> {
    let mut reader = Reader::new(bytes);
    if reader.remaining() < MAGIC.len() || reader.take(MAGIC.len(), "the start")? != MAGIC {
        return Err(JournalFileError::NotAJournal);
    }
    let version = reader.number("the version")?;
    if version != VERSION {
        return Err(JournalFileError::Version { found: version, read: VERSION });
    }
    let count = reader.count(17, "the components")?;
    let mut components = Vec::with_capacity(count);
    for _ in 0..count {
        let name = interned(reader.text("a component's name")?);
        let digest = TermDigest::new(reader.wide("a component's digest")?);
        components.push(ComponentIdentity { name, digest });
    }
    let count = reader.count(1, "the names")?;
    let mut names = Vec::with_capacity(count);
    for _ in 0..count {
        names.push(HeldName::new(reader.text("a name")?));
    }
    let count = reader.count(1, "the definitions")?;
    let mut definitions = Vec::with_capacity(count);
    for _ in 0..count {
        definitions.push(interned(reader.text("a definition's name")?));
    }
    let count = reader.count(2, "the values")?;
    let mut stored = Vec::with_capacity(count);
    for _ in 0..count {
        stored.push(stored_value(&mut reader)?);
    }
    let count = reader.count(2, "the arguments")?;
    let mut arguments = Vec::with_capacity(count);
    for _ in 0..count {
        arguments.push(argument(&mut reader)?);
    }
    let count = reader.count(2, "the kept lists")?;
    let mut kept = Vec::with_capacity(count);
    for _ in 0..count {
        let name = NameId::new(place(&mut reader, "a kept list's name")?);
        let length = reader.count(1, "a kept list's entries")?;
        let mut entries = Vec::with_capacity(length);
        for _ in 0..length {
            entries.push(value_id(place(&mut reader, "a kept list's entry")?));
        }
        kept.push(KeptHistory { name, entries });
    }
    let count = reader.count(2, "the current kept lists")?;
    let mut current_kept = HashMap::with_capacity(count);
    for _ in 0..count {
        let name = NameId::new(place(&mut reader, "a kept list's name")?);
        let list = KeptId::new(place(&mut reader, "a kept list")?);
        current_kept.insert(name, list);
    }
    let count = reader.count(10, "the entries")?;
    let mut entries = Vec::with_capacity(count);
    for _ in 0..count {
        entries.push(entry(&mut reader)?);
    }
    let count = reader.count(1, "the shown entries")?;
    let mut shown = Vec::with_capacity(count);
    for _ in 0..count {
        shown.push(EntryIndex::new(place(&mut reader, "a shown entry")?));
    }
    let count = reader.count(1, "the inputs")?;
    let mut inputs = Vec::with_capacity(count);
    for _ in 0..count {
        inputs.push(input(&mut reader)?);
    }
    let position = Position(reader.small("the position")?);
    let encodings = reader.number("the count of encodings")?;
    let limit = ByteLimit::bytes(reader.number("the limit on a value's bytes")?);
    let replay = reader.small("the depth of replays")?;
    let replay = NonZeroU32::new(replay)
        .map(ReplayDepth::new)
        .ok_or_else(|| reader.malformed("the depth of replays"))?;
    if reader.remaining() > 0 {
        return Err(JournalFileError::TrailingBytes { offset: reader.offset() });
    }
    let end = reader.offset();
    let mut journal = Journal::with_replay(limit, replay);
    journal.components = components;
    journal.component_places =
        journal.components.iter().enumerate().map(|(at, &c)| (c, ComponentId::new(at))).collect();
    journal.names = names;
    journal.name_places =
        journal.names.iter().enumerate().map(|(at, n)| (n.clone(), NameId::new(at))).collect();
    journal.definitions = definitions;
    journal.definition_places = journal
        .definitions
        .iter()
        .enumerate()
        .map(|(at, &definition)| (definition, DefinitionId::new(at)))
        .collect();
    journal.values = Values::from_stored(stored);
    journal.arguments = arguments;
    journal.kept = kept;
    journal.current_kept = current_kept;
    journal.entries = entries;
    journal.shown = shown;
    journal.inputs = inputs;
    journal.position = Cell::new(position);
    journal.encodings = encodings;
    check(&journal).map_err(|what| JournalFileError::Malformed { offset: end, what })?;
    check_values(&journal).map_err(|what| JournalFileError::Malformed { offset: end, what })?;
    Ok(journal)
}

/// A place in a table, which is `what`.
fn place(reader: &mut Reader<'_>, what: &'static str) -> Result<usize, JournalFileError> {
    reader.small(what).map(|place| place as usize)
}

/// The handle of the value at `place`.
fn value_id(place: usize) -> ValueId {
    ValueId::new(place)
}

/// A value: how it is kept, and the entry that first returned it.
fn stored_value(reader: &mut Reader<'_>) -> Result<StoredValue, JournalFileError> {
    let at = reader.offset();
    let form = match reader.byte("a value's form")? {
        0 => {
            let digest = TermDigest::new(reader.wide("a value's digest")?);
            let nodes = reader.number("a value's nodes")?;
            let at = reader.offset();
            let written = match reader.byte("a value's encoding")? {
                0 => {
                    let length = reader.length("a tree's bits")?;
                    let bytes = reader.bytes("a tree's bits")?;
                    if bytes.len() != length.div_ceil(8) {
                        return Err(JournalFileError::Malformed {
                            offset: at,
                            what: "a tree's bits",
                        });
                    }
                    let mut bits = Bits::new();
                    for position in 0..length {
                        bits.push(bytes[position / 8] & (0x80 >> (position % 8)) != 0);
                    }
                    Written::Tree(bits)
                }
                1 => Written::Graph(reader.bytes("a graph")?.to_vec()),
                _ => {
                    return Err(JournalFileError::Malformed {
                        offset: at,
                        what: "a value's encoding",
                    });
                }
            };
            Form::Term { digest, written, nodes }
        }
        1 => Form::Packed(packed(reader)?),
        2 => {
            let digest = TermDigest::new(reader.wide("a value's digest")?);
            let nodes = reader.number("a value's nodes")?;
            let depth = reader.small("a value's depth of replays")?;
            Form::Replayed { digest, nodes, depth }
        }
        _ => return Err(JournalFileError::Malformed { offset: at, what: "a value's form" }),
    };
    let producer =
        reader.optional("a value's producer", |reader| place(reader, "a value's producer"))?;
    Ok(StoredValue { form, producer: producer.map(EntryIndex::new) })
}

/// A list of numbers, packed, its words as many as its numbers take.
fn packed(reader: &mut Reader<'_>) -> Result<Packed, JournalFileError> {
    let at = reader.offset();
    let words = |reader: &mut Reader<'_>| -> Result<Vec<u64>, JournalFileError> {
        let count = reader.count(1, "packed words")?;
        (0..count).map(|_| reader.number("a packed word")).collect()
    };
    let malformed = JournalFileError::Malformed { offset: at, what: "a packed list" };
    match reader.byte("a packed list's kind")? {
        0 => {
            let width = reader.small("a packed list's width")?;
            let count = reader.length("a packed list's numbers")?;
            let words = words(reader)?;
            let fits = (1..=64).contains(&width)
                && count.checked_mul(width as usize).map(|bits| bits.div_ceil(64))
                    == Some(words.len());
            if !fits {
                return Err(malformed);
            }
            Ok(Packed::Signed(PackedSigned { width, count, words }))
        }
        1 => {
            let precision = reader.small("a packed list's precision")?;
            let exponent = reader.small("a packed list's exponent")?;
            let count = reader.length("a packed list's numbers")?;
            let words = words(reader)?;
            let width = (precision + exponent) as usize;
            let fits = PACKED_FORMATS.contains(&(precision, exponent))
                && count.checked_mul(width).map(|bits| bits.div_ceil(64)) == Some(words.len());
            if !fits {
                return Err(malformed);
            }
            Ok(Packed::Floats(PackedFloats { precision, exponent, count, words }))
        }
        2 => Ok(Packed::Church(reader.number("a numeral's count")?)),
        3 => Ok(Packed::Churches(words(reader)?)),
        _ => Err(JournalFileError::Malformed { offset: at, what: "a packed list's kind" }),
    }
}

/// An argument, by what stands for it.
fn argument(reader: &mut Reader<'_>) -> Result<Argument, JournalFileError> {
    let at = reader.offset();
    Ok(match reader.byte("an argument's kind")? {
        0 => Argument::Value(value_id(place(reader, "an argument's value")?)),
        1 => Argument::Result(EntryIndex::new(place(reader, "an argument's entry")?)),
        2 => Argument::Constant(NameId::new(place(reader, "an argument's name")?)),
        3 => Argument::Built(NameId::new(place(reader, "an argument's name")?)),
        4 => Argument::Kept {
            list: KeptId::new(place(reader, "an argument's kept list")?),
            length: reader.small("a kept list's length")?,
        },
        5 => Argument::Row {
            matrix: NameId::new(place(reader, "a row's matrix")?),
            row: reader.small("a row")?,
        },
        6 => Argument::Entry {
            list: KeptId::new(place(reader, "an argument's kept list")?),
            entry: reader.small("a kept list's entry")?,
        },
        7 => Argument::Prepared {
            by: DefinitionId::new(place(reader, "a preparing definition")?),
            from: source(reader)?,
        },
        _ => return Err(JournalFileError::Malformed { offset: at, what: "an argument's kind" }),
    })
}

/// What a prepared value was prepared from.
fn source(reader: &mut Reader<'_>) -> Result<Source, JournalFileError> {
    let at = reader.offset();
    Ok(match reader.byte("a prepared value's source")? {
        0 => Source::Value(value_id(place(reader, "a source's value")?)),
        1 => Source::Result(EntryIndex::new(place(reader, "a source's entry")?)),
        2 => Source::Row {
            matrix: NameId::new(place(reader, "a row's matrix")?),
            row: reader.small("a row")?,
        },
        3 => Source::Entry {
            list: KeptId::new(place(reader, "a source's kept list")?),
            entry: reader.small("a kept list's entry")?,
        },
        _ => {
            return Err(JournalFileError::Malformed {
                offset: at,
                what: "a prepared value's source",
            });
        }
    })
}

/// An entry: one application.
fn entry(reader: &mut Reader<'_>) -> Result<Entry, JournalFileError> {
    let component = ComponentId::new(place(reader, "an entry's component")?);
    let at = reader.offset();
    let stage = match reader.byte("an entry's stage")? {
        0 => Stage::Native,
        1 => Stage::Reduce,
        2 => Stage::Compare,
        3 => Stage::Descend,
        _ => return Err(JournalFileError::Malformed { offset: at, what: "an entry's stage" }),
    };
    let descents = Descents::new(reader.small("an entry's descents")?);
    let parent =
        reader.optional("an entry's parent", |reader| place(reader, "an entry's parent"))?;
    let position = Position(reader.small("an entry's position")?);
    let first = reader.small("an entry's first argument")?;
    let count = reader.small("an entry's count of arguments")?;
    let result =
        reader.optional("an entry's result", |reader| place(reader, "an entry's result"))?;
    let passings = reader.optional("an entry's passings", |reader| {
        let at = reader.offset();
        let count = reader.count(1, "an entry's passings")?;
        if count > Passings::MAXIMUM {
            return Err(JournalFileError::Malformed { offset: at, what: "an entry's passings" });
        }
        let mut passings = Vec::with_capacity(count);
        for _ in 0..count {
            let at = reader.offset();
            passings.push(match reader.byte("a passing")? {
                0 => Passing::Entered,
                1 => Passing::Root,
                2 => Passing::Made,
                3 => Passing::Returned,
                _ => return Err(JournalFileError::Malformed { offset: at, what: "a passing" }),
            });
        }
        Ok(Passings::new(&passings))
    })?;
    let cost_in_run = reader.optional("an entry's cost in the run", cost)?;
    let cost_alone = reader.optional("an entry's cost alone", cost)?;
    Ok(Entry {
        component,
        stage,
        descents,
        parent: parent.map(EntryIndex::new),
        position,
        arguments: Arguments { first, count },
        result: result.map(value_id),
        passings,
        cost_in_run,
        cost_alone,
    })
}

/// What a reduction cost.
fn cost(reader: &mut Reader<'_>) -> Result<Cost, JournalFileError> {
    Ok(Cost {
        beta_steps: reader.number("beta-steps")?,
        instructions: reader.number("instructions")?,
        read_back_steps: reader.number("steps of reading back")?,
    })
}

/// One call the run was made with.
fn input(reader: &mut Reader<'_>) -> Result<RunInput, JournalFileError> {
    let tokens = |reader: &mut Reader<'_>| -> Result<Vec<TokenId>, JournalFileError> {
        let count = reader.count(1, "tokens")?;
        (0..count).map(|_| reader.small("a token").map(TokenId::new)).collect()
    };
    let at = reader.offset();
    Ok(match reader.byte("an input's kind")? {
        0 => RunInput::Encode {
            bytes: reader.bytes("encoded text")?.to_vec(),
            tokens: tokens(reader)?,
        },
        1 => RunInput::Step { token: TokenId::new(reader.small("a token")?) },
        2 => {
            let at = reader.offset();
            let chosen = match reader.byte("how a token was chosen")? {
                0 => Chosen::Greatest,
                1 => {
                    let table = HeldName::new(reader.text("a table's name")?);
                    let bytes = reader.bytes("a generator's state")?;
                    let bits = (0..bytes.len() * 8)
                        .map(|position| (bytes[position / 8] >> (position % 8)) & 1 == 1);
                    Chosen::Drawn { table, state: Natural::from_bits(bits) }
                }
                _ => {
                    return Err(JournalFileError::Malformed {
                        offset: at,
                        what: "how a token was chosen",
                    });
                }
            };
            let at = reader.offset();
            let from_last_step = match reader.byte("where a token was chosen from")? {
                0 => false,
                1 => true,
                _ => {
                    return Err(JournalFileError::Malformed {
                        offset: at,
                        what: "where a token was chosen from",
                    });
                }
            };
            RunInput::Choose {
                chosen,
                from_last_step,
                token: TokenId::new(reader.small("a token")?),
            }
        }
        3 => RunInput::Decode {
            tokens: tokens(reader)?,
            bytes: reader.bytes("decoded text")?.to_vec(),
        },
        4 => RunInput::Reset,
        _ => return Err(JournalFileError::Malformed { offset: at, what: "an input's kind" }),
    })
}

/// Every place in `journal` within the table it refers into, an entry's
/// parent and the results it reads before it, and the shown entries in
/// order: what the accessors and the unpacker index by without checking.
fn check(journal: &Journal) -> Result<(), &'static str> {
    let (values, names, entries) =
        (journal.values.stored().len(), journal.names.len(), journal.entries.len());
    let kept_length =
        |list: KeptId| journal.kept.get(list.index()).map(|history| history.entries.len());
    let value = |value: ValueId, what| if value.index() < values { Ok(()) } else { Err(what) };
    let name = |name: NameId, what| if name.index() < names { Ok(()) } else { Err(what) };
    let kept_entry = |list: KeptId, entry: u32, what| match kept_length(list) {
        Some(length) if (entry as usize) < length => Ok(()),
        _ => Err(what),
    };
    for stored in journal.values.stored() {
        if stored.producer.is_some_and(|producer| producer.index() >= entries) {
            return Err("a value's producer");
        }
    }
    for history in &journal.kept {
        name(history.name, "a kept list's name")?;
        for &entry in &history.entries {
            value(entry, "a kept list's entry")?;
        }
    }
    for (&list_name, &list) in &journal.current_kept {
        name(list_name, "a kept list's name")?;
        if list.index() >= journal.kept.len() {
            return Err("a kept list");
        }
    }
    for (index, entry) in journal.entries.iter().enumerate() {
        let before =
            |earlier: EntryIndex, what| if earlier.index() < index { Ok(()) } else { Err(what) };
        if entry.component.index() >= journal.components.len() {
            return Err("an entry's component");
        }
        if let Some(parent) = entry.parent {
            before(parent, "an entry's parent")?;
        }
        if let Some(result) = entry.result {
            value(result, "an entry's result")?;
        }
        let (first, count) = (entry.arguments.first as usize, entry.arguments.count as usize);
        let Some(arguments) =
            first.checked_add(count).and_then(|end| journal.arguments.get(first..end))
        else {
            return Err("an entry's arguments");
        };
        for &argument in arguments {
            match argument {
                Argument::Value(argument) => value(argument, "an argument's value")?,
                Argument::Result(earlier) => before(earlier, "an argument's entry")?,
                Argument::Constant(argument) | Argument::Built(argument) => {
                    name(argument, "an argument's name")?;
                }
                Argument::Kept { list, length } => match kept_length(list) {
                    Some(kept) if length as usize <= kept => {}
                    _ => return Err("an argument's kept list"),
                },
                Argument::Row { matrix, .. } => name(matrix, "a row's matrix")?,
                Argument::Entry { list, entry } => {
                    kept_entry(list, entry, "an argument's kept list")?;
                }
                Argument::Prepared { by, from } => {
                    if by.index() >= journal.definitions.len() {
                        return Err("a preparing definition");
                    }
                    match from {
                        Source::Value(source) => value(source, "a source's value")?,
                        Source::Result(earlier) => before(earlier, "a source's entry")?,
                        Source::Row { matrix, .. } => name(matrix, "a row's matrix")?,
                        Source::Entry { list, entry } => {
                            kept_entry(list, entry, "a source's kept list")?;
                        }
                    }
                }
            }
        }
    }
    if !journal.shown.windows(2).all(|pair| pair[0] < pair[1])
        || journal.shown.last().is_some_and(|last| last.index() >= entries)
    {
        return Err("the shown entries");
    }
    Ok(())
}

/// Every value kept as a term decoded and found to have its digest, in a
/// store started again as it grows, so that a value is what the run
/// passed and not only bytes that decode.
fn check_values(journal: &Journal) -> Result<(), &'static str> {
    const STORE_NODES: usize = 1 << 22;
    let mut store = TermStore::new();
    let mut digester = Digester::new();
    for stored in journal.values.stored() {
        let Form::Term { digest, written, .. } = &stored.form else { continue };
        if store.len() > STORE_NODES {
            store = TermStore::new();
            digester = Digester::new();
        }
        let term = match written {
            Written::Tree(bits) => blc::decode(bits, &mut store).map_err(|_| "a tree")?,
            Written::Graph(bytes) => graph::decode(bytes, &mut store).map_err(|_| "a graph")?,
        };
        if digester.digest(&store, term) != *digest {
            return Err("a value that is not the term of its digest");
        }
    }
    Ok(())
}
