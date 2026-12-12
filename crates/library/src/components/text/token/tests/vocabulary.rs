use super::super::vocabulary::check_count;
use super::super::{Entry, Rank, Shortcut, Start, TokenId, Vocabulary, VocabularyError};
use super::{bytes_and, on_bytes};

fn text(bytes: &[u8], rank: u32) -> Entry {
    Entry::Text { bytes: bytes.to_vec(), rank: Rank::new(rank) }
}

fn fallbacks() -> Vec<Entry> {
    (0..=u8::MAX).map(Entry::Byte).collect()
}

#[test]
fn every_split_of_a_text_into_two_texts_is_a_pair() {
    let vocabulary = on_bytes(&[b"ab", b"bc", b"abc", b"abcd"], Shortcut::Never);
    let token = |bytes: &[u8]| vocabulary.text(bytes).unwrap();
    let pairs: Vec<_> = vocabulary.pairs().collect();
    assert_eq!(
        pairs,
        [
            (token(b"a"), token(b"b"), token(b"ab")),
            (token(b"a"), token(b"bc"), token(b"abc")),
            (token(b"b"), token(b"c"), token(b"bc")),
            (token(b"ab"), token(b"c"), token(b"abc")),
            (token(b"abc"), token(b"d"), token(b"abcd")),
        ]
    );
    assert_eq!(vocabulary.pair_count(), 5);
    assert_eq!(vocabulary.pair(token(b"a"), token(b"bc")), Some(token(b"abc")));
    assert_eq!(vocabulary.pair(token(b"b"), token(b"a")), None);
    assert_eq!(vocabulary.rank(token(b"abcd")), Some(Rank::new(259)));
}

#[test]
fn a_vocabulary_answers_for_its_entries() {
    let mut entries = fallbacks();
    entries.push(text(b"a", 0));
    entries.push(Entry::Special(b"<s>".to_vec()));
    let vocabulary = Vocabulary::new(entries, Start::Characters, Shortcut::WholePiece).unwrap();
    assert_eq!(vocabulary.token_count(), 258);
    assert_eq!(
        (vocabulary.start(), vocabulary.shortcut()),
        (Start::Characters, Shortcut::WholePiece)
    );
    assert_eq!(vocabulary.fallback(0x41), Some(TokenId::new(0x41)));
    assert_eq!(vocabulary.text(b"a"), Some(TokenId::new(256)));
    assert_eq!(vocabulary.text(b"<s>"), None);
    assert_eq!(vocabulary.rank(TokenId::new(257)), None);
    assert_eq!(vocabulary.entry(TokenId::new(257)).map(Entry::bytes), Some(b"<s>".as_slice()));
    assert_eq!(vocabulary.entry(TokenId::new(65)).map(Entry::bytes), Some(b"A".as_slice()));
    assert_eq!(vocabulary.entry(TokenId::new(258)), None);
    assert_eq!(vocabulary.entries().len(), 258);
}

#[test]
fn a_text_has_bytes() {
    let mut entries = bytes_and(&[b"ab"]);
    entries.push(text(b"", 300));
    let error = Vocabulary::new(entries, Start::Bytes, Shortcut::Never).unwrap_err();
    assert_eq!(error, VocabularyError::EmptyText { token: TokenId::new(257) });
    assert_eq!(error.to_string(), "the text of token 257 has no bytes");
}

#[test]
fn two_texts_have_different_bytes() {
    let error =
        Vocabulary::new(bytes_and(&[b"ab", b"ab"]), Start::Bytes, Shortcut::Never).unwrap_err();
    assert_eq!(
        error,
        VocabularyError::RepeatedText { token: TokenId::new(257), first: TokenId::new(256) }
    );
    assert_eq!(error.to_string(), "token 257 has the same text as token 256");
}

#[test]
fn a_byte_falls_back_to_one_token() {
    let mut entries = fallbacks();
    entries.push(Entry::Byte(0x0A));
    let error = Vocabulary::new(entries, Start::Characters, Shortcut::Never).unwrap_err();
    let expected = VocabularyError::RepeatedByte {
        byte: 0x0A,
        token: TokenId::new(256),
        first: TokenId::new(10),
    };
    assert_eq!(error, expected);
    assert_eq!(error.to_string(), "byte 0x0A falls back to both token 10 and token 256");
}

#[test]
fn starting_as_bytes_needs_a_text_for_every_byte() {
    let mut entries = bytes_and(&[]);
    entries.remove(0x7F);
    entries.remove(0x41);
    entries.extend(fallbacks());
    let error = Vocabulary::new(entries, Start::Bytes, Shortcut::Never).unwrap_err();
    assert_eq!(error, VocabularyError::MissingByte { byte: 0x41 });
    assert_eq!(
        error.to_string(),
        "byte 0x41 has no text of its own, which a vocabulary that starts as bytes needs"
    );
}

#[test]
fn starting_as_characters_needs_a_fallback_for_every_byte() {
    let mut entries = fallbacks();
    entries.remove(0xC3);
    entries.extend(bytes_and(&[]));
    let error = Vocabulary::new(entries, Start::Characters, Shortcut::Never).unwrap_err();
    assert_eq!(error, VocabularyError::MissingFallback { byte: 0xC3 });
    assert_eq!(
        error.to_string(),
        "byte 0xC3 has no token to fall back to, which a vocabulary that starts as characters needs"
    );
}

#[test]
fn there_are_no_more_entries_than_token_numbers() {
    let tokens = usize::try_from(u64::from(u32::MAX) + 1).expect("a 64-bit host");
    assert_eq!(check_count(tokens), Ok(()));
    assert_eq!(check_count(0), Ok(()));
    let error = check_count(tokens + 1).unwrap_err();
    assert_eq!(error, VocabularyError::TooManyTokens { count: tokens + 1 });
    assert_eq!(
        error.to_string(),
        "4294967297 entries are more than there are token numbers, 4294967296"
    );
    assert_eq!(TokenId::from_index(tokens - 1), Some(TokenId::new(u32::MAX)));
    assert_eq!(TokenId::from_index(tokens), None);
}
