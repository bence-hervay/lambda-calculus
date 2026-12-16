//! Journals written as bytes and read back, and bytes that are not one.

use lambda_library::StandardLibrary;
use lambda_library::evaluation::{
    ComponentIdentity, Evaluator, HeldName, PreparedValue, SharedValue, Stage,
};
use lambda_library::evaluation::{Staged, TermCell};
use lambda_library::number::Natural;
use lambda_library::{Integer, Library};
use lambda_reduce::{Fuel, MachineOptions};
use lambda_syntax::graph::ByteLimit;
use lambda_term::{NodeLimit, TermDigest, TermStore, term_digest};

use super::super::tests::{
    AddPrepared, heads_and_rows_compared, journal_of, library_with_a_preparation, weights,
};
use super::super::value::Form;
use super::super::{Argument, HeldTable, Journal, RecordError, Sources, Unpacker};
use super::JournalFileError;
use super::bytes::{Reader, Writer};
use crate::model::{Position, TokenId};
use crate::run::inputs::{Chosen, RunInput};

/// Every table of `read` is that of `written`.
fn assert_same(read: &Journal, written: &Journal) {
    assert_eq!(read.entries, written.entries);
    assert_eq!(read.arguments, written.arguments);
    assert_eq!(read.components, written.components);
    assert_eq!(read.component_places, written.component_places);
    assert_eq!(read.names, written.names);
    assert_eq!(read.name_places, written.name_places);
    assert_eq!(read.definitions, written.definitions);
    assert_eq!(read.definition_places, written.definition_places);
    assert_eq!(read.values.stored(), written.values.stored());
    assert_eq!(read.values.bits(), written.values.bits());
    let kept = |journal: &Journal| -> Vec<_> {
        journal.kept.iter().map(|history| (history.name, history.entries.clone())).collect()
    };
    assert_eq!(kept(read), kept(written));
    assert_eq!(read.current_kept, written.current_kept);
    assert_eq!(read.shown, written.shown);
    assert_eq!(read.inputs, written.inputs);
    assert_eq!(read.position(), written.position());
    assert_eq!(read.size(), written.size());
    assert_eq!((read.limit, read.replay), (written.limit, written.replay));
    assert_eq!(read.failure(), None);
}

/// Every call a run can be made with, one of each.
fn every_input() -> Vec<RunInput> {
    let drawn = Chosen::Drawn {
        table: HeldName::new("sampling"),
        state: Natural::from_u128(0x1234_5678_9abc_def0_0fed_cba9_8765_4321),
    };
    vec![
        RunInput::Encode { bytes: b" Once".to_vec(), tokens: vec![TokenId::new(403)] },
        RunInput::Step { token: TokenId::new(1) },
        RunInput::Choose { chosen: Chosen::Greatest, from_last_step: true, token: TokenId::new(7) },
        RunInput::Choose { chosen: drawn, from_last_step: false, token: TokenId::new(511) },
        RunInput::Choose {
            chosen: Chosen::Drawn { table: HeldName::new("zero"), state: Natural::zero() },
            from_last_step: true,
            token: TokenId::new(0),
        },
        RunInput::Decode { tokens: vec![TokenId::new(1), TokenId::new(2)], bytes: b"ab".to_vec() },
        RunInput::Reset,
    ]
}

/// A journal of two positions of a small Llama, its products and heads
/// descended into, with a kept list a head and every call a run is made
/// with, and the library it was made with.
fn journal_of_a_run() -> (Library, Journal) {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let mut journal = journal_of(&mut library, &weights(), heads_and_rows_compared, &[3, 1]);
    journal.set_inputs(every_input());
    (library, journal)
}

#[test]
fn a_journal_read_back_is_the_journal_written_and_writes_the_same_bytes() {
    let (_, journal) = journal_of_a_run();
    assert!(journal.entries.iter().any(|entry| entry.passings.is_some()));
    assert!(journal.arguments.iter().any(|argument| matches!(argument, Argument::Kept { .. })));
    let bytes = journal.to_bytes().expect("complete");
    let read = Journal::from_bytes(&bytes).expect("read back");
    assert_same(&read, &journal);
    assert_eq!(read.to_bytes().expect("complete"), bytes);
}

#[test]
fn a_journal_with_prepared_values_reads_back() {
    let mut library = library_with_a_preparation();
    let (x, one) = (Integer::from(5), Integer::from(1));
    let (value, prepared) = (TermCell::new(), TermCell::new());
    let p = PreparedValue::new(SharedValue::new(&x, &value), &prepared);
    let compare = |_: &ComponentIdentity| Stage::Compare;
    let journal = Journal::new(ByteLimit::DEFAULT);
    let mut staged = Staged::with_observer(&mut library, compare, journal, Fuel::UNLIMITED);
    for position in [0, 1] {
        staged.observer().set_position(Position(position));
        assert_eq!(staged.apply::<AddPrepared>((p, &one)), Ok(Integer::from(6)));
        staged.finish_step();
    }
    let journal = staged.into_observer();
    assert!(journal.arguments.iter().any(|argument| matches!(argument, Argument::Prepared { .. })));
    let read = Journal::from_bytes(&journal.to_bytes().expect("complete")).expect("read back");
    assert_same(&read, &journal);
    assert_eq!(read.definition(super::super::DefinitionId::new(0)), "test_prepare");
}

#[test]
fn a_journal_read_back_unpacks_to_the_same_terms_in_another_library() {
    let (made_with, journal) = journal_of_a_run();
    let read = Journal::from_bytes(&journal.to_bytes().expect("complete")).expect("read back");
    // A library made again, as a later process makes it.
    let StandardLibrary { library, .. } = StandardLibrary::new();
    let weights = weights();
    let held = HeldTable::llama(&weights);
    let total = journal.intervals().last().expect("reduced").end;
    let mut terms = Vec::new();
    for (journal, library) in [(&journal, &made_with), (&read, &library)] {
        let sources = Sources { journal, library, held: &held };
        let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
        let mut store = TermStore::new();
        let mut digests: Vec<TermDigest> = Vec::new();
        for beta_steps in [0, total / 3, total] {
            let reached = unpacker
                .run_term_at(sources, beta_steps, &mut store, NodeLimit::UNLIMITED)
                .expect("ran");
            digests.push(term_digest(&store, reached.term));
        }
        terms.push(digests);
    }
    assert_eq!(terms[0], terms[1]);
}

#[test]
fn a_journal_that_could_not_record_is_not_written() {
    let (_, mut journal) = journal_of_a_run();
    let failure = RecordError::ValueTooLong {
        component: journal.components[0],
        error: lambda_syntax::graph::EncodingTooLong { length: 9, limit: ByteLimit::bytes(8) },
    };
    journal.fail(failure.clone());
    assert_eq!(journal.to_bytes(), Err(failure));
}

#[test]
fn bytes_that_do_not_begin_as_a_journal_or_are_of_another_version_are_refused() {
    let (_, journal) = journal_of_a_run();
    let bytes = journal.to_bytes().expect("complete");
    assert_eq!(Journal::from_bytes(&[]).err(), Some(JournalFileError::NotAJournal));
    assert_eq!(Journal::from_bytes(b"lambda").err(), Some(JournalFileError::NotAJournal));
    let mut other = bytes.clone();
    other[0] ^= 1;
    assert_eq!(Journal::from_bytes(&other).err(), Some(JournalFileError::NotAJournal));
    let mut later = bytes[..super::MAGIC.len()].to_vec();
    later.push(2);
    later.extend_from_slice(&bytes[super::MAGIC.len() + 1..]);
    assert_eq!(
        Journal::from_bytes(&later).err(),
        Some(JournalFileError::Version { found: 2, read: super::VERSION })
    );
}

#[test]
fn a_journal_cut_short_anywhere_is_refused() {
    let (_, journal) = journal_of_a_run();
    let bytes = journal.to_bytes().expect("complete");
    let step = (bytes.len() / 300).max(1);
    for end in (0..bytes.len()).filter(|&end| end < 400 || end % step == 0) {
        let read = Journal::from_bytes(&bytes[..end]);
        assert!(read.is_err(), "cut at {end} of {}", bytes.len());
    }
    let mut longer = bytes.clone();
    longer.push(0);
    assert_eq!(
        Journal::from_bytes(&longer).err(),
        Some(JournalFileError::TrailingBytes { offset: bytes.len() })
    );
}

#[test]
fn a_changed_byte_is_refused_or_read_and_never_panics() {
    let (_, journal) = journal_of_a_run();
    let bytes = journal.to_bytes().expect("complete");
    let step = (bytes.len() / 500).max(1);
    let mut refused = 0;
    for at in (super::MAGIC.len()..bytes.len()).step_by(step) {
        for flip in [0x01, 0x80, 0xff] {
            let mut changed = bytes.clone();
            changed[at] ^= flip;
            if Journal::from_bytes(&changed).is_err() {
                refused += 1;
            }
        }
    }
    assert!(refused > 0);
}

/// The journal of a run with `change` made to it, written and read back.
fn changed(change: impl FnOnce(&mut Journal)) -> Result<Journal, JournalFileError> {
    let (_, mut journal) = journal_of_a_run();
    change(&mut journal);
    Journal::from_bytes(&journal.to_bytes().expect("complete"))
}

/// What the error of a journal read back with `change` says is malformed.
fn malformed(change: impl FnOnce(&mut Journal)) -> &'static str {
    match changed(change) {
        Err(JournalFileError::Malformed { what, .. }) => what,
        other => panic!("not malformed: {:?}", other.map(|journal| journal.len())),
    }
}

#[test]
fn a_place_outside_its_table_is_refused() {
    let values = |journal: &Journal| journal.values.stored().len();
    let entries = |journal: &Journal| journal.entries.len();
    assert_eq!(
        malformed(|journal| {
            let past = values(journal);
            journal.arguments[0] = Argument::Value(super::super::ValueId::new(past));
        }),
        "an argument's value"
    );
    assert_eq!(
        malformed(|journal| journal.entries[0].parent = Some(super::super::EntryIndex::new(0))),
        "an entry's parent"
    );
    assert_eq!(
        malformed(|journal| {
            let last = entries(journal) - 1;
            journal.arguments[0] = Argument::Result(super::super::EntryIndex::new(last));
        }),
        "an argument's entry"
    );
    assert_eq!(
        malformed(|journal| journal.entries[0].arguments.count = u32::MAX),
        "an entry's arguments"
    );
    assert_eq!(
        malformed(|journal| {
            let past = journal.components.len();
            journal.entries[0].component = super::super::ComponentId::new(past);
        }),
        "an entry's component"
    );
    assert_eq!(
        malformed(|journal| {
            let past = entries(journal);
            journal.shown.push(super::super::EntryIndex::new(past));
        }),
        "the shown entries"
    );
    assert_eq!(
        malformed(|journal| {
            let list = journal.kept.len();
            journal.arguments[0] =
                Argument::Kept { list: super::super::KeptId::new(list), length: 0 };
        }),
        "an argument's kept list"
    );
}

#[test]
fn a_value_that_is_not_the_term_of_its_digest_is_refused() {
    let what = malformed(|journal| {
        let stored = &mut journal.values.stored;
        let term = stored.iter_mut().find(|value| matches!(value.form, Form::Term { .. }));
        let Some(Form::Term { digest, .. }) = term.map(|value| &mut value.form) else {
            panic!("a value kept as a term")
        };
        *digest = TermDigest::new(digest.get() ^ 1);
    });
    assert_eq!(what, "a value that is not the term of its digest");
}

#[test]
fn numbers_are_read_from_their_one_encoding_and_counts_within_the_bytes_left() {
    let mut writer = Writer::default();
    for number in [0, 1, 127, 128, 300, u64::from(u32::MAX), u64::MAX] {
        writer.number(number);
    }
    let mut reader = Reader::new(&writer.bytes);
    for number in [0, 1, 127, 128, 300, u64::from(u32::MAX), u64::MAX] {
        assert_eq!(reader.number("a number"), Ok(number));
    }
    assert_eq!(reader.remaining(), 0);
    // One written in more bytes than it takes, one past 64 bits, one cut
    // off.
    let refused = [
        &[0x80, 0x00][..],
        &[0xff; 9][..],
        &[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02][..],
    ];
    for bytes in refused {
        let error = Reader::new(bytes).number("a number");
        assert!(
            matches!(
                error,
                Err(JournalFileError::Malformed { offset: 0, .. }
                    | JournalFileError::Truncated { .. })
            ),
            "{bytes:?}: {error:?}"
        );
    }
    assert_eq!(
        Reader::new(&[0x80, 0x00]).number("a number"),
        Err(JournalFileError::Malformed { offset: 0, what: "a number" })
    );
    // A count larger than the bytes left could hold, before anything is
    // made for it.
    let mut writer = Writer::default();
    writer.number(1 << 40);
    writer.byte(0);
    assert_eq!(
        Reader::new(&writer.bytes).count(1, "the entries"),
        Err(JournalFileError::Truncated { offset: 0, what: "the entries" })
    );
}

#[test]
fn every_error_says_where_and_what() {
    let errors = [
        JournalFileError::NotAJournal,
        JournalFileError::Version { found: 2, read: 1 },
        JournalFileError::Truncated { offset: 12, what: "the entries" },
        JournalFileError::Malformed { offset: 40, what: "an entry's parent" },
        JournalFileError::TrailingBytes { offset: 99 },
    ];
    let messages: Vec<String> = errors.iter().map(ToString::to_string).collect();
    assert!(messages[1].contains("version 2"));
    assert!(messages[2].contains("byte 12") && messages[2].contains("the entries"));
    assert!(messages[3].contains("byte 40") && messages[3].contains("an entry's parent"));
    assert!(messages[4].contains("byte 99"));
}
