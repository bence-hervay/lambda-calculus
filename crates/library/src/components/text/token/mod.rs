//! Tokens: a model's vocabulary, and byte strings encoded into its tokens
//! and decoded back.
//!
//! A [`Vocabulary`] numbers its [entries](Entry) from zero, each a
//! [`TokenId`]. A *text* is a non-empty byte string that encoding makes,
//! with a [`Rank`]; a *byte* entry is the token a byte falls back to when
//! the character it belongs to is no text; a *special* entry is a token
//! that encoding never makes, such as the one that starts a sequence, and
//! that decoding writes as its bytes.
//!
//! # Encoding
//!
//! [`specification::encode`] turns a byte string into tokens in three
//! steps.
//!
//! 1. If the vocabulary takes the [`Shortcut`] and the whole byte string
//!    is a text, it is that token.
//! 2. The byte string [starts](Start) as tokens: every byte as its text of
//!    one byte, or every character as its text, a character that is no
//!    text falling back to the tokens of its bytes.
//! 3. As long as two adjacent tokens are texts whose bytes, one after the
//!    other, are a third text, the pair whose third text has the least
//!    rank merges into it, the leftmost of pairs with equal ranks.
//!
//! This one mechanism is how the tokenizers of the models we mean to run
//! encode, a rank being a score:
//!
//! * llama2.c merges the adjacent pair whose concatenation has the
//!   highest score, the first of equal ones, after starting from
//!   characters that fall back to bytes. [`Rank::dense_from_scores`]
//!   turns its scores into ranks.
//! * tiktoken, and with it Llama 3, joins the adjacent parts whose
//!   concatenation has the lowest rank, after starting from bytes, and
//!   takes a piece that is a token as it is: the shortcut.
//! * A Hugging Face byte-level BPE lists the pairs that merge, in order,
//!   rather than every pair whose concatenation is a text: `SmolLM2` has
//!   `" "`, `"the"` and `" the"`, and lists no merge of the first two.
//!   [`Vocabulary::with_merges`] makes a vocabulary whose pairs are the
//!   list alone ([`Pairs::Listed`]), each ranked by its place, which
//!   merges as Hugging Face's BPE does, also where several merges make one
//!   text, as in the list of `BitNet`, converted from tiktoken's ranks;
//!   [`Vocabulary::check_merges`] tells whether a list agrees with
//!   the ranks of every split instead. Such a BPE leaves out a byte that
//!   is no token, which [`Start::KnownBytes`] does too.
//!
//! What a tokenizer does around these steps is left to its caller:
//! llama2.c puts a space before the text and the token that starts a
//! sequence before that, and leaves the space out when it decodes the
//! token after it; Llama 3 cuts text into pieces with a regular expression
//! and encodes each, and wraps a conversation in special tokens.
//!
//! [`specification::decode`] writes the bytes of every token, one after
//! another: a text its bytes, a byte entry its byte, a special entry its
//! bytes. A byte string decodes back from its tokens whatever it is,
//! because every byte that is no part of a text falls back to a token of
//! its own.
//!
//! # Files
//!
//! [`file`](mod@file) reads a vocabulary from text and writes it back, one token a
//! line, with every problem in a file reported at its place.
//!
//! # The terms
//!
//! [`vocabulary_term`] makes the term of a vocabulary, a [`Tokenizer`]: a
//! tuple of tables, each a [trie](crate::components::data::trie) keyed by
//! binary numerals, which it counts before it makes them and checks
//! against a limit on nodes. A byte is a [`Byte`] and a token a [`Token`],
//! both binary numerals. The components each take the vocabulary first:
//!
//! * `token_decode v tokens` is the list of the bytes of every token, one
//!   token after another: [`specification::decode_total`]. A number that
//!   is no token of the vocabulary has no bytes, where
//!   [`specification::decode`] rejects it.
//! * `token_encode v bytes` is [`specification::encode`]: the token of the
//!   whole byte string if the vocabulary takes the shortcut and merging
//!   would not make the same token, and otherwise the tokens it starts as,
//!   merged.
//! * `token_start v bytes` is the second stage alone,
//!   [`specification::start`].
//! * `token_merge v tokens` is the third stage alone,
//!   [`specification::merge`].
//!
//! A merge does not look at every pair: the tokens are the leaves of a
//! balanced tree whose every node knows the pair below it to merge first,
//! so that a merge goes down one path and back up, and looks pairs up only
//! where the tokens beside a boundary changed. Merging `n` tokens costs a
//! number of beta-steps that grows as `n log n`, and a law of the group
//! says so.
//!
//! ```
//! use std::rc::Rc;
//!
//! use lambda_library::components::text::token::{
//!     Entry, Rank, Shortcut, Start, TokenId, Vocabulary, vocabulary_term,
//! };
//! use lambda_library::cost::DEFAULT_NODE_LIMIT;
//! use lambda_library::StandardLibrary;
//! use lambda_reduce::Fuel;
//!
//! // Every byte, and "ab" after them.
//! let mut entries: Vec<Entry> = (0..=255)
//!     .map(|byte| Entry::Text { bytes: vec![byte], rank: Rank::new(u32::from(byte)) })
//!     .collect();
//! entries.push(Entry::Text { bytes: b"ab".to_vec(), rank: Rank::new(256) });
//! let vocabulary = Rc::new(Vocabulary::new(entries, Start::Bytes, Shortcut::Never)?);
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let tokenizer = vocabulary_term(&vocabulary, library.store_mut(), DEFAULT_NODE_LIMIT)?;
//! let encoded = components.text.token.encode().apply(&tokenizer, library.store_mut());
//! let tokens = encoded.apply_to(b"cab".to_vec(), library.store_mut());
//! assert_eq!(tokens.reference(), Ok(&vec![TokenId::new(99), TokenId::new(256)]));
//! let evaluated = library.evaluate(tokens.term(), Fuel::DEFAULT);
//! assert_eq!(evaluated, Ok(vec![TokenId::new(99), TokenId::new(256)]));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # In a staged run
//!
//! [`Encode`] and [`Decode`] are `token_encode` and `token_decode` as
//! [components](crate::evaluation::Component), whose applications a staged
//! run reduces, computes natively or compares, each as its policy says.
//! The vocabulary is a large constant passed by name: [`hold`] builds its
//! term once, in the store of the run, and every application is handed
//! that term as it is.

mod checks;
mod component;
mod entry;
mod error;
pub mod file;
mod identity;
mod laws;
mod merges;
mod rank;
mod sampled;
mod scheme;
pub mod specification;
mod term;
#[cfg(test)]
mod tests;
mod vocabulary;

pub use self::component::{Decode, Encode, HeldVocabulary, hold};
pub use self::entry::Entry;
pub use self::error::VocabularyError;
pub use self::identity::TokenId;
pub use self::merges::{Merge, MergesError};
pub use self::rank::{Rank, ScoreError};
pub use self::scheme::{Pairs, Shortcut, Start};
pub(in crate::components::text) use self::term::build as build_vocabulary;
pub use self::term::{TooManyNodes, vocabulary_term};
pub use self::vocabulary::Vocabulary;

use std::rc::Rc;

use crate::component_group;
use crate::components::Naming;
use crate::reference::native::binary;
use crate::typed::{Byte, Function2, List, Token, Tokenizer};

component_group! {
    /// Encoding byte strings into the tokens of a vocabulary, and decoding
    /// tokens into bytes.
    pub struct Tokens {
        family: "text",
        group: "token",
        names: Naming::Prefixed(&["token"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// The bytes of every token, one token after another. A number that
    /// is no token of the vocabulary has none, where
    /// [`specification::decode`] rejects it: the reference is
    /// [`specification::decode_total`].
    decode = "token_decode": Function2<Tokenizer, List<Token>, List<Byte>>
        => binary(|vocabulary: Rc<Vocabulary>, tokens: Vec<TokenId>| {
            specification::decode_total(&vocabulary, &tokens)
        }),
        checked with checks::token_lists;
    /// The tokens a byte string starts as, before any merge.
    start = "token_start": Function2<Tokenizer, List<Byte>, List<Token>>
        => binary(|vocabulary: Rc<Vocabulary>, bytes: Vec<u8>| specification::start(&vocabulary, &bytes)),
        checked with checks::byte_lists;
    /// A list of tokens with every pair merged that merges.
    merge = "token_merge": Function2<Tokenizer, List<Token>, List<Token>>
        => binary(|vocabulary: Rc<Vocabulary>, tokens: Vec<TokenId>| specification::merge(&vocabulary, tokens)),
        checked with checks::token_lists;
    /// The tokens of a byte string.
    encode = "token_encode": Function2<Tokenizer, List<Byte>, List<Token>>
        => binary(|vocabulary: Rc<Vocabulary>, bytes: Vec<u8>| specification::encode(&vocabulary, &bytes)),
        checked with checks::byte_lists;
}
