//! The tokenizers and texts the components are checked on: small
//! tokenizers with special tokens and without, with every order of the
//! split, and texts that find special tokens, overlapping ones and parts
//! of them.

use std::rc::Rc;

use super::{Pipeline, PipelineParts, pipeline_term};
use crate::components::text::split::SplitStep;
use crate::components::text::token::{Shortcut, TokenId};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::library::Library;
use crate::reference::{Specified, Supply};
use crate::typed::{List, Text, TextTokenizer, Token};

/// A tokenizer and a second argument, which the components are checked
/// on.
pub(super) type Arguments<T> = (Specified<TextTokenizer>, Specified<T>);

fn id(number: u32) -> TokenId {
    TokenId::new(number)
}

/// The 256 bytes; " t" (256), " th" (257), " the" (258), "in" (259); and
/// the special tokens "<|end|>" (260) and "<|e" (261), cut by `split`,
/// taking the shortcut if `shortcut` says so.
pub(super) fn parts(split: Vec<SplitStep>, shortcut: Shortcut) -> PipelineParts {
    let mut tokens: Vec<Vec<u8>> = (0..=u8::MAX).map(|byte| vec![byte]).collect();
    for text in [&b" t"[..], b" th", b" the", b"in", b"<|end|>", b"<|e"] {
        tokens.push(text.to_vec());
    }
    PipelineParts {
        tokens,
        merges: vec![
            (id(u32::from(b' ')), id(u32::from(b't'))),
            (id(256), id(u32::from(b'h'))),
            (id(u32::from(b'i')), id(u32::from(b'n'))),
            (id(257), id(u32::from(b'e'))),
        ],
        split,
        special: vec![id(260), id(261)],
        shortcut,
        begin: None,
    }
}

/// The tokenizers: `SmolLM2`'s split, the split in the other order with
/// the shortcut and a token of the beginning, and no split and no special
/// tokens.
fn pipelines() -> [Rc<Pipeline>; 3] {
    let both = vec![SplitStep::Digits, SplitStep::Gpt2];
    let mut bare = parts(Vec::new(), Shortcut::Never);
    bare.special.clear();
    [
        Rc::new(Pipeline::new(parts(both, Shortcut::Never)).expect("a tokenizer")),
        Rc::new(
            Pipeline::new(PipelineParts {
                begin: Some(id(261)),
                ..parts(vec![SplitStep::Gpt2, SplitStep::Digits], Shortcut::WholePiece)
            })
            .expect("a tokenizer"),
        ),
        Rc::new(Pipeline::new(bare).expect("a tokenizer")),
    ]
}

/// Texts with special tokens: at the start and the end, one after
/// another, one whose text starts another's, parts of one, and special
/// tokens between words, numbers and characters of several bytes.
pub(super) const TEXTS: [&str; 10] = [
    "",
    "in the end<|end|>",
    "<|end|><|end|>",
    "<|e<|end|><|en",
    " the 2025 thin<|e",
    "<|<|end|>it's",
    "the  <|end|>  the\n",
    "é<|e😀 the",
    "It's 2025:  done",
    "they'll be in, 3 thin",
];

/// The term of `pipeline` in the library's store.
fn tokenizer(pipeline: &Rc<Pipeline>, library: &mut Library) -> Specified<TextTokenizer> {
    pipeline_term(pipeline, library.store_mut(), DEFAULT_NODE_LIMIT)
        .expect("a small tokenizer is far below the limit")
}

/// Every tokenizer with every text.
pub(super) fn texts(library: &mut Library) -> Supply<Arguments<Text>> {
    let mut supply = Vec::new();
    for pipeline in pipelines() {
        let term = tokenizer(&pipeline, library);
        for text in TEXTS {
            supply.push((term.clone(), Specified::value(text.to_owned(), library.store_mut())));
        }
    }
    Ok(supply)
}

/// Every tokenizer with the tokens of every text, and with a list of
/// every token and numbers that are no token.
pub(super) fn token_lists(library: &mut Library) -> Supply<Arguments<List<Token>>> {
    let mut supply = Vec::new();
    for pipeline in pipelines() {
        let term = tokenizer(&pipeline, library);
        let mut lists: Vec<Vec<TokenId>> = TEXTS.iter().map(|text| pipeline.encode(text)).collect();
        let count = u32::try_from(pipeline.vocabulary().token_count()).expect("a small vocabulary");
        lists.push((0..count).map(TokenId::new).collect());
        lists.push([0, count, 1 << 20, count - 1].map(TokenId::new).into());
        for tokens in lists {
            supply.push((term.clone(), Specified::value(tokens, library.store_mut())));
        }
    }
    Ok(supply)
}
