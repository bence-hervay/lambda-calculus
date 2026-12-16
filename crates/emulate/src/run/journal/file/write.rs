//! A journal written as bytes.

use lambda_library::evaluation::{Passing, Stage};

use super::super::Journal;
use super::super::entry::{Argument, Cost, Entry, Source};
use super::super::value::{Form, Packed, StoredValue, Written};
use super::bytes::Writer;
use super::{MAGIC, VERSION};
use crate::run::inputs::{Chosen, RunInput};

/// The bytes of `journal`, which has recorded every application.
pub(super) fn write(journal: &Journal) -> Vec<u8> {
    let mut writer = Writer::default();
    writer.bytes.extend_from_slice(MAGIC);
    writer.number(VERSION);
    writer.count(journal.components.len());
    for component in &journal.components {
        writer.text(component.name);
        writer.wide(component.digest.get());
    }
    writer.count(journal.names.len());
    for name in &journal.names {
        writer.text(name.as_str());
    }
    writer.count(journal.definitions.len());
    for definition in &journal.definitions {
        writer.text(definition);
    }
    let values = journal.values.stored();
    writer.count(values.len());
    for value in values {
        stored_value(&mut writer, value);
    }
    writer.count(journal.arguments.len());
    for &argument in &journal.arguments {
        self::argument(&mut writer, argument);
    }
    writer.count(journal.kept.len());
    for history in &journal.kept {
        writer.count(history.name.index());
        writer.count(history.entries.len());
        for value in &history.entries {
            writer.count(value.index());
        }
    }
    let mut current: Vec<_> = journal.current_kept.iter().collect();
    current.sort_unstable();
    writer.count(current.len());
    for (name, list) in current {
        writer.count(name.index());
        writer.count(list.index());
    }
    writer.count(journal.entries.len());
    for entry in &journal.entries {
        self::entry(&mut writer, entry);
    }
    writer.count(journal.shown.len());
    for entry in &journal.shown {
        writer.count(entry.index());
    }
    writer.count(journal.inputs.len());
    for input in &journal.inputs {
        self::input(&mut writer, input);
    }
    writer.number(u64::from(journal.position().0));
    writer.number(journal.encodings);
    writer.number(journal.limit.get());
    writer.number(u64::from(journal.replay.get()));
    writer.bytes
}

/// A value: how it is kept, and the entry that first returned it.
fn stored_value(writer: &mut Writer, value: &StoredValue) {
    match &value.form {
        Form::Term { digest, written, nodes } => {
            writer.byte(0);
            writer.wide(digest.get());
            writer.number(*nodes);
            match written {
                Written::Tree(bits) => {
                    writer.byte(0);
                    writer.count(bits.len());
                    writer.bytes(bits.as_bytes());
                }
                Written::Graph(bytes) => {
                    writer.byte(1);
                    writer.bytes(bytes);
                }
            }
        }
        Form::Packed(packed) => {
            writer.byte(1);
            self::packed(writer, packed);
        }
        Form::Replayed { digest, nodes, depth } => {
            writer.byte(2);
            writer.wide(digest.get());
            writer.number(*nodes);
            writer.number(u64::from(*depth));
        }
    }
    writer.optional(value.producer, |writer, entry| writer.count(entry.index()));
}

/// A list of numbers, packed.
fn packed(writer: &mut Writer, packed: &Packed) {
    let words = |writer: &mut Writer, words: &[u64]| {
        writer.count(words.len());
        for &word in words {
            writer.number(word);
        }
    };
    match packed {
        Packed::Signed(signed) => {
            writer.byte(0);
            writer.number(u64::from(signed.width));
            writer.count(signed.count);
            words(writer, &signed.words);
        }
        Packed::Floats(floats) => {
            writer.byte(1);
            writer.number(u64::from(floats.precision));
            writer.number(u64::from(floats.exponent));
            writer.count(floats.count);
            words(writer, &floats.words);
        }
        Packed::Church(count) => {
            writer.byte(2);
            writer.number(*count);
        }
        Packed::Churches(counts) => {
            writer.byte(3);
            words(writer, counts);
        }
    }
}

/// An argument, by what stands for it.
fn argument(writer: &mut Writer, argument: Argument) {
    match argument {
        Argument::Value(value) => {
            writer.byte(0);
            writer.count(value.index());
        }
        Argument::Result(entry) => {
            writer.byte(1);
            writer.count(entry.index());
        }
        Argument::Constant(name) => {
            writer.byte(2);
            writer.count(name.index());
        }
        Argument::Built(name) => {
            writer.byte(3);
            writer.count(name.index());
        }
        Argument::Kept { list, length } => {
            writer.byte(4);
            writer.count(list.index());
            writer.number(u64::from(length));
        }
        Argument::Row { matrix, row } => {
            writer.byte(5);
            writer.count(matrix.index());
            writer.number(u64::from(row));
        }
        Argument::Entry { list, entry } => {
            writer.byte(6);
            writer.count(list.index());
            writer.number(u64::from(entry));
        }
        Argument::Prepared { by, from } => {
            writer.byte(7);
            writer.count(by.index());
            source(writer, from);
        }
    }
}

/// What a prepared value was prepared from.
fn source(writer: &mut Writer, source: Source) {
    match source {
        Source::Value(value) => {
            writer.byte(0);
            writer.count(value.index());
        }
        Source::Result(entry) => {
            writer.byte(1);
            writer.count(entry.index());
        }
        Source::Row { matrix, row } => {
            writer.byte(2);
            writer.count(matrix.index());
            writer.number(u64::from(row));
        }
        Source::Entry { list, entry } => {
            writer.byte(3);
            writer.count(list.index());
            writer.number(u64::from(entry));
        }
    }
}

/// An entry: one application.
fn entry(writer: &mut Writer, entry: &Entry) {
    writer.count(entry.component.index());
    writer.byte(match entry.stage {
        Stage::Native => 0,
        Stage::Reduce => 1,
        Stage::Compare => 2,
        Stage::Descend => 3,
    });
    writer.number(u64::from(entry.descents.get()));
    writer.optional(entry.parent, |writer, parent| writer.count(parent.index()));
    writer.number(u64::from(entry.position.0));
    writer.number(u64::from(entry.arguments.first));
    writer.number(u64::from(entry.arguments.count));
    writer.optional(entry.result, |writer, value| writer.count(value.index()));
    writer.optional(entry.passings, |writer, passings| {
        writer.count(passings.len());
        for index in 0..passings.len() {
            writer.byte(match passings.get(index).expect("one of its arguments") {
                Passing::Entered => 0,
                Passing::Root => 1,
                Passing::Made => 2,
                Passing::Returned => 3,
            });
        }
    });
    writer.optional(entry.cost_in_run, cost);
    writer.optional(entry.cost_alone, cost);
}

/// What a reduction cost.
fn cost(writer: &mut Writer, cost: Cost) {
    writer.number(cost.beta_steps);
    writer.number(cost.instructions);
    writer.number(cost.read_back_steps);
}

/// One call the run was made with.
fn input(writer: &mut Writer, input: &RunInput) {
    let tokens = |writer: &mut Writer, tokens: &[crate::model::TokenId]| {
        writer.count(tokens.len());
        for token in tokens {
            writer.number(u64::from(token.get()));
        }
    };
    match input {
        RunInput::Encode { bytes, tokens: encoded } => {
            writer.byte(0);
            writer.bytes(bytes);
            tokens(writer, encoded);
        }
        RunInput::Step { token } => {
            writer.byte(1);
            writer.number(u64::from(token.get()));
        }
        RunInput::Choose { chosen, from_last_step, token } => {
            writer.byte(2);
            match chosen {
                Chosen::Greatest => writer.byte(0),
                Chosen::Drawn { table, state } => {
                    writer.byte(1);
                    writer.text(table.as_str());
                    let bits: Vec<bool> = state.bits().collect();
                    let mut bytes = vec![0_u8; bits.len().div_ceil(8)];
                    for (position, _) in bits.iter().enumerate().filter(|(_, bit)| **bit) {
                        bytes[position / 8] |= 1 << (position % 8);
                    }
                    writer.bytes(&bytes);
                }
            }
            writer.byte(u8::from(*from_last_step));
            writer.number(u64::from(token.get()));
        }
        RunInput::Decode { tokens: decoded, bytes } => {
            writer.byte(3);
            tokens(writer, decoded);
            writer.bytes(bytes);
        }
        RunInput::Reset => writer.byte(4),
    }
}
