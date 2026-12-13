//! How the cost of a whole tokenizer grows with the length of the text: in
//! proportion to it, for every byte is looked for among the special
//! tokens, read into a character, split and encoded within its piece. A
//! law of the same prose with the split done natively, only the pieces
//! encoded as terms, stands beside it, and the difference between the two
//! is what the split costs as a term.

use std::rc::Rc;

use lambda_reduce::MachineOptions;

use super::{Pipeline, PipelineParts, Pipelines, pipeline_term};
use crate::components::text::split::{SplitStep, split};
use crate::components::text::token::{Shortcut, TokenId, vocabulary_term};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::cost::law::{Growth, Input, Pattern, Shape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::typed::{Byte, List, Text};

/// A pattern whose bits do not matter: only the size does.
const SIZE_ONLY: [Pattern; 1] = [Pattern::Ones];

/// A line of prose, written for these laws: words after spaces, a
/// contraction, a number, punctuation and a line break.
pub(super) const PROSE: &str = "The machine reads the words of a line, and it's in no hurry: 12 of them cost what they cost.\n";

/// Merges of English, each of a left and a right text, the first to merge
/// first: written by hand for these laws, as a trained vocabulary has
/// them.
const MERGES: [(&str, &str); 36] = [
    (" ", "t"),
    ("h", "e"),
    (" t", "he"),
    ("i", "n"),
    ("in", "g"),
    (" ", "a"),
    ("e", "r"),
    ("o", "n"),
    (" a", "n"),
    (" an", "d"),
    (" ", "o"),
    (" o", "f"),
    (" ", "s"),
    ("e", "d"),
    ("r", "e"),
    ("e", "s"),
    (" ", "w"),
    (" t", "o"),
    ("i", "s"),
    (" ", "is"),
    ("a", "t"),
    ("e", "n"),
    (" ", "c"),
    ("o", "r"),
    (" w", "h"),
    ("a", "l"),
    ("l", "y"),
    (" ", "m"),
    ("i", "t"),
    (" ", "in"),
    (" ", "it"),
    ("o", "u"),
    (" ", "r"),
    ("e", "a"),
    ("ea", "d"),
    (" c", "o"),
];

/// A tokenizer of prose: the 256 bytes, the texts that [`MERGES`] make and
/// the special token `<|endoftext|>`, cut by the split of `SmolLM2`.
pub(super) fn prose() -> Pipeline {
    let mut tokens: Vec<Vec<u8>> = (0..=u8::MAX).map(|byte| vec![byte]).collect();
    let mut merges = Vec::new();
    for (left, right) in MERGES {
        let made = [left.as_bytes(), right.as_bytes()].concat();
        if !tokens.contains(&made) {
            tokens.push(made);
        }
        let token = |text: &str| {
            let index = tokens.iter().position(|bytes| bytes == text.as_bytes());
            TokenId::from_index(index.expect("a merge joins texts made before it"))
                .expect("a small vocabulary")
        };
        merges.push((token(left), token(right)));
    }
    let special = TokenId::from_index(tokens.len()).expect("a small vocabulary");
    tokens.push(b"<|endoftext|>".to_vec());
    let parts = PipelineParts {
        tokens,
        merges,
        split: vec![SplitStep::Digits, SplitStep::Gpt2],
        special: vec![special],
        shortcut: Shortcut::Never,
        begin: None,
    };
    Pipeline::new(parts).expect("the merges make a tokenizer")
}

/// The definition `name` of the standard library.
fn defined(library: &Library, name: &str) -> lambda_term::TermId {
    library.lookup(name).unwrap_or_else(|| panic!("{name} is defined"))
}

/// `count` lines of prose.
fn lines(input: Input) -> String {
    PROSE.repeat(usize::try_from(input.size).expect("a size of a law is small"))
}

/// The laws of the group.
pub(super) fn laws(pipelines: &Pipelines) -> Vec<Growth> {
    let encode = pipelines.encode().term().term();
    vec![
        // The tokens of k lines of prose, by the whole tokenizer as a term:
        // 59 560 beta-steps a line of 93 bytes, about 640 a byte (62 400
        // without closed sharing). It is no exact polynomial with closed
        // sharing.
        Growth {
            name: "pipeline_encode prose (k × line)".into(),
            workload: Workload::new(move |library, input: Input| {
                let pipeline = Rc::new(prose());
                let tokenizer = pipeline_term(&pipeline, library.store_mut(), DEFAULT_NODE_LIMIT)
                    .expect("a small tokenizer is far below the limit")
                    .term()
                    .term();
                let text = Text::encode(&lines(input), library.store_mut()).term();
                library.store_mut().app_many(encode, [tokenizer, text])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 1..=12,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Bounded { degree: 1, leading: 47_000..=78_000 },
        },
        // The same lines split natively, every piece encoded as a term, an
        // exact polynomial (closed_forms.md): the split as a term, with the
        // special tokens looked for at every byte, adds about three fifths
        // to it.
        Growth {
            name: "map (token_encode prose) (pieces of k × line)".into(),
            workload: Workload::new(move |library, input: Input| {
                let pipeline = Rc::new(prose());
                let vocabulary =
                    vocabulary_term(pipeline.vocabulary(), library.store_mut(), DEFAULT_NODE_LIMIT)
                        .expect("a small vocabulary is far below the limit")
                        .term()
                        .term();
                let text = lines(input);
                let pieces: Vec<Vec<u8>> = split(pipeline.split(), &text)
                    .into_iter()
                    .map(|piece| text.as_bytes()[piece].to_vec())
                    .collect();
                let pieces = List::<List<Byte>>::encode(&pieces, library.store_mut()).term();
                let map = defined(library, "map");
                let token_encode = defined(library, "token_encode");
                let store = library.store_mut();
                let encoded = store.app(token_encode, vocabulary);
                store.app_many(map, [encoded, pieces])
            }),
            patterns: SIZE_ONLY.to_vec(),
            sizes: 1..=12,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 1, leading: 28_000..=46_000 },
        },
    ]
}
