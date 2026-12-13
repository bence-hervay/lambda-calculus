//! The choices that set tokenizers apart around the merging.

use lambda_term::option::named_option;

/// How encoding starts a byte string as tokens, before any merge.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Start {
    /// Every byte as its text of one byte, as byte-level BPE does
    /// (GPT-2, tiktoken, Llama 3). Every byte must have such a text.
    Bytes,
    /// Every byte that has a text of one byte as that text, any other as
    /// the token it falls back to, if it has one, and left out if not, so
    /// that the bytes on either side of it can merge.
    ///
    /// This is what Hugging Face's BPE does without a token for unknowns:
    /// it drops a byte that is no token. `SmolLM2` has no token for 21
    /// bytes: the control characters `0x04`, `0x06`, `0x13`, `0x14`, `0x16`
    /// and `0x1D`; `0xC0`, `0xC1` and `0xF5` to `0xFF`, which UTF-8 never
    /// uses; and `0xF1` and `0xF2`, which begin the characters of planes 4
    /// to 11. Its tokenizer encodes `"\u{4}"` as no tokens at all.
    KnownBytes,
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
        KnownBytes => "known-bytes",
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
    /// merges, each ranked by its place in the list: a text may be made
    /// by a split that is not listed, or by several that are.
    Listed,
}

named_option! {
    Pairs: "pairs" {
        Splits => "splits",
        Listed => "listed",
    }
}
