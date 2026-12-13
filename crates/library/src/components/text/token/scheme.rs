//! The choices that set tokenizers apart around the merging.

use lambda_term::option::named_option;

/// How encoding starts a byte string as tokens, before any merge.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Start {
    /// Every byte as its text of one byte, as byte-level BPE does
    /// (GPT-2, tiktoken, Llama 3). Every byte must have such a text.
    Bytes,
    /// Every character as its text, and a character that is no text as
    /// the tokens its bytes fall back to, as llama2.c does. A character is
    /// a byte and the continuation bytes (`0b10xx_xxxx`) after it, four
    /// bytes at most, so that bytes that are not UTF-8 are characters too.
    /// Every byte must have a token to fall back to.
    Characters,
}

named_option! {
    Start: "start" {
        Bytes => "bytes",
        Characters => "characters",
    }
}

/// Whether a byte string that is a text is that token before any merge.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Shortcut {
    /// Never: the merges alone decide, as in llama2.c.
    Never,
    /// A whole byte string that is a text is that token, as in tiktoken
    /// and so in Llama 3, whose Hugging Face form calls it
    /// `ignore_merges`.
    WholePiece,
}

named_option! {
    Shortcut: "shortcut" {
        Never => "never",
        WholePiece => "whole-piece",
    }
}

/// Which two adjacent texts merge, and into what.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Pairs {
    /// Any two texts whose bytes, one after the other, are a third text,
    /// as llama2.c and tiktoken merge: the pairs are found by splitting
    /// every text in two at every place.
    Splits,
    /// Only the pairs a list of merges names, as a Hugging Face BPE
    /// merges: a text may be made by a split that is not listed.
    Listed,
}

named_option! {
    Pairs: "pairs" {
        Splits => "splits",
        Listed => "listed",
    }
}
