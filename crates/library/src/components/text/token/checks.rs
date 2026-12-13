//! The vocabularies and inputs the components are checked on: three small
//! vocabularies built for the purpose, one of each start, with byte
//! strings and lists of tokens that take every path through encoding.

use std::rc::Rc;

use super::{Entry, Rank, Shortcut, Start, TokenId, Vocabulary, specification, vocabulary_term};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::library::Library;
use crate::reference::{Specified, Supply};
use crate::typed::{Byte, List, Token, Tokenizer};

/// A vocabulary and a list, the arguments a component is checked on.
pub(super) type Arguments<T> = (Specified<Tokenizer>, Specified<List<T>>);

/// A text with its rank.
fn text(bytes: &[u8], rank: u32) -> Entry {
    Entry::Text { bytes: bytes.to_vec(), rank: Rank::new(rank) }
}

/// A vocabulary that starts as bytes and takes the shortcut, as tiktoken
/// does: every byte, then pairs of equal rank, a chain of merges, a text
/// that merging never makes, and a character of two bytes.
pub(super) fn bytes_vocabulary() -> Vocabulary {
    let mut entries: Vec<Entry> =
        (0..=u8::MAX).map(|byte| text(&[byte], u32::from(byte))).collect();
    entries.extend([
        text(b"ab", 300),
        text(b"bc", 300),
        text(b"abc", 301),
        text(b"aa", 302),
        text(b"aaaa", 303),
        text(b"aaaaaaaa", 304),
        text(b"xyz", 305),
        text("é".as_bytes(), 306),
        text("éa".as_bytes(), 299),
        text(b"cab", 307),
    ]);
    Vocabulary::new(entries, Start::Bytes, Shortcut::WholePiece).expect("a vocabulary")
}

/// A vocabulary that starts as characters, falls back to bytes and never
/// takes the shortcut, as llama2.c does: three special tokens, a token for
/// every byte, characters, among them one of two bytes and one of four,
/// and texts made of them.
pub(super) fn characters_vocabulary() -> Vocabulary {
    let mut entries = vec![
        Entry::Special(b"<unk>".to_vec()),
        Entry::Special(b"<s>".to_vec()),
        Entry::Special(b"</s>".to_vec()),
    ];
    entries.extend((0..=u8::MAX).map(Entry::Byte));
    entries.extend([
        text(b"a", 20),
        text(b"b", 21),
        text(b"c", 22),
        text(b" ", 23),
        text("é".as_bytes(), 24),
        text("😀".as_bytes(), 25),
        text(b"ab", 3),
        text(b"bc", 3),
        text(b"abc", 4),
        text(b" a", 5),
        text(" é".as_bytes(), 1),
        text("ab😀".as_bytes(), 2),
    ]);
    Vocabulary::new(entries, Start::Characters, Shortcut::Never).expect("a vocabulary")
}

/// A vocabulary that starts as the bytes it knows and merges only the
/// pairs it lists, as Hugging Face's BPE does: no text for the bytes
/// `0x04`, `z` and `0xFF`, a byte to fall back on for `0xFF`, and texts
/// that no listed pair makes, among them `abc` as `a` and `bc`.
pub(super) fn known_bytes_vocabulary() -> Vocabulary {
    let unknown = [0x04, b'z', 0xFF];
    let mut entries: Vec<Entry> = (0..=u8::MAX)
        .filter(|byte| !unknown.contains(byte))
        .map(|byte| text(&[byte], u32::from(byte)))
        .collect();
    entries.push(Entry::Byte(0xFF));
    let made = [
        ("ab", 300),
        ("bc", 301),
        ("abc", 302),
        ("xy", 303),
        ("yx", 304),
        ("aa", 305),
        ("aaaa", 306),
        ("é", 307),
    ];
    entries.extend(made.iter().map(|(bytes, rank)| text(bytes.as_bytes(), *rank)));
    let token = |bytes: &[u8]| {
        let index = entries
            .iter()
            .position(|entry| matches!(entry, Entry::Text { bytes: own, .. } if own == bytes))
            .expect("a text of the vocabulary");
        TokenId::from_index(index).expect("a small vocabulary")
    };
    let merges = [
        (token(b"a"), token(b"b")),
        (token(b"b"), token(b"c")),
        (token(b"ab"), token(b"c")),
        (token(b"x"), token(b"y")),
        (token(b"a"), token(b"a")),
        (token(b"aa"), token(b"aa")),
        (token(&[0xC3]), token(&[0xA9])),
    ];
    Vocabulary::with_merges(entries, Start::KnownBytes, Shortcut::Never, &merges)
        .expect("a vocabulary")
}

/// The byte strings the components are checked on: the empty string,
/// texts, strings that merge in several ways, characters of two and four
/// bytes, bytes that are no character, and bytes that some vocabulary
/// has no token for.
pub(super) fn byte_strings() -> Vec<Vec<u8>> {
    let strings: [&[u8]; 16] = [
        b"",
        b"a",
        b"abc",
        b"abcab",
        "aéa".as_bytes(),
        b"aaaaaaaaaaa",
        b"xyz",
        b"xyzxyz",
        "é aé".as_bytes(),
        "ab😀 é".as_bytes(),
        &[0xC3],
        &[0xFF, 0xA9, b'a'],
        &[0xF0, 0x9F, 0x98, 0x80, 0x80, b'a'],
        &[0x80, 0x80, 0x80, 0x80, 0x80],
        &[0, 0xFF],
        &[b'a', 0x04, b'b', b'c', b'y', b'x', b'z'],
    ];
    strings.map(<[u8]>::to_vec).into()
}

/// The three vocabularies, shared.
fn vocabularies() -> [Rc<Vocabulary>; 3] {
    [
        Rc::new(bytes_vocabulary()),
        Rc::new(characters_vocabulary()),
        Rc::new(known_bytes_vocabulary()),
    ]
}

/// The term of `vocabulary` in the library's store.
fn tokenizer(vocabulary: &Rc<Vocabulary>, library: &mut Library) -> Specified<Tokenizer> {
    vocabulary_term(vocabulary, library.store_mut(), DEFAULT_NODE_LIMIT)
        .expect("a small vocabulary is far below the limit")
}

/// Every vocabulary with every byte string.
pub(super) fn byte_lists(library: &mut Library) -> Supply<Arguments<Byte>> {
    let mut supply = Vec::new();
    for vocabulary in vocabularies() {
        let term = tokenizer(&vocabulary, library);
        for bytes in byte_strings() {
            supply.push((term.clone(), Specified::value(bytes, library.store_mut())));
        }
    }
    Ok(supply)
}

/// Every vocabulary with the tokens every byte string starts as, and with
/// lists that hold tokens of every kind and numbers that are no token.
pub(super) fn token_lists(library: &mut Library) -> Supply<Arguments<Token>> {
    let mut supply = Vec::new();
    for vocabulary in vocabularies() {
        let term = tokenizer(&vocabulary, library);
        let mut lists: Vec<Vec<TokenId>> =
            byte_strings().iter().map(|bytes| specification::start(&vocabulary, bytes)).collect();
        let count = u32::try_from(vocabulary.token_count()).expect("a small vocabulary");
        lists.push((0..count).map(TokenId::new).collect());
        lists.push([0, count, 1 << 20, count - 1].map(TokenId::new).into());
        for tokens in lists {
            supply.push((term.clone(), Specified::value(tokens, library.store_mut())));
        }
    }
    Ok(supply)
}
