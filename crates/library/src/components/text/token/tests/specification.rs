use super::super::specification::{DecodeError, decode, decode_total, encode};
use super::super::{Entry, Rank, Shortcut, Start, TokenId, Vocabulary};
use super::trainer::{PARAGRAPHS, train_on_bytes, train_on_characters};
use super::{on_bytes, samples};

/// The bytes of `tokens`, as one string.
fn texts(vocabulary: &Vocabulary, tokens: &[TokenId]) -> Vec<String> {
    tokens
        .iter()
        .map(|&token| {
            String::from_utf8_lossy(vocabulary.entry(token).unwrap().bytes()).into_owned()
        })
        .collect()
}

#[test]
fn the_pair_that_makes_the_text_of_least_rank_merges_first_wherever_it_stands() {
    // "bc" ranks before "ab", so "abc" is cut after the "a".
    let vocabulary = on_bytes(&[b"bc", b"ab"], Shortcut::Never);
    assert_eq!(texts(&vocabulary, &encode(&vocabulary, b"abc")), ["a", "bc"]);
    let vocabulary = on_bytes(&[b"ab", b"bc"], Shortcut::Never);
    assert_eq!(texts(&vocabulary, &encode(&vocabulary, b"abc")), ["ab", "c"]);
}

#[test]
fn of_pairs_with_equal_ranks_the_leftmost_merges_first() {
    let mut entries = super::bytes_and(&[]);
    entries.push(Entry::Text { bytes: b"aa".to_vec(), rank: Rank::new(300) });
    let vocabulary = Vocabulary::new(entries, Start::Bytes, Shortcut::Never).unwrap();
    assert_eq!(texts(&vocabulary, &encode(&vocabulary, b"aaa")), ["aa", "a"]);
    assert_eq!(texts(&vocabulary, &encode(&vocabulary, b"aaaaa")), ["aa", "aa", "a"]);
    // Two texts of one rank: the pair on the left merges, and the one it
    // overlapped is gone.
    let mut entries = super::bytes_and(&[]);
    entries.push(Entry::Text { bytes: b"ab".to_vec(), rank: Rank::new(300) });
    entries.push(Entry::Text { bytes: b"bc".to_vec(), rank: Rank::new(300) });
    let vocabulary = Vocabulary::new(entries, Start::Bytes, Shortcut::Never).unwrap();
    assert_eq!(texts(&vocabulary, &encode(&vocabulary, b"abc")), ["ab", "c"]);
}

#[test]
fn merging_goes_on_with_the_texts_merges_make() {
    let vocabulary = on_bytes(&[b"ab", b"abab", b"ababab"], Shortcut::Never);
    assert_eq!(texts(&vocabulary, &encode(&vocabulary, b"abababab")), ["abab", "abab"]);
    assert_eq!(texts(&vocabulary, &encode(&vocabulary, b"ababab")), ["ababab"]);
}

#[test]
fn the_shortcut_takes_a_whole_text_that_merges_would_not_reach() {
    // No two texts make "abc", so only the shortcut finds it.
    let never = on_bytes(&[b"abc"], Shortcut::Never);
    let whole = on_bytes(&[b"abc"], Shortcut::WholePiece);
    assert_eq!(texts(&never, &encode(&never, b"abc")), ["a", "b", "c"]);
    assert_eq!(texts(&whole, &encode(&whole, b"abc")), ["abc"]);
    assert_eq!(texts(&whole, &encode(&whole, b"abcabc")), ["a", "b", "c", "a", "b", "c"]);
    assert_eq!(encode(&whole, b""), Vec::<TokenId>::new());
}

/// A vocabulary that starts as characters: the 256 fallbacks, then `texts`.
fn on_characters(texts: &[&str]) -> Vocabulary {
    let mut entries: Vec<Entry> = (0..=u8::MAX).map(Entry::Byte).collect();
    for (rank, text) in (0..).zip(texts) {
        entries.push(Entry::Text { bytes: text.as_bytes().to_vec(), rank: Rank::new(rank) });
    }
    Vocabulary::new(entries, Start::Characters, Shortcut::Never).unwrap()
}

#[test]
fn a_character_that_is_no_text_falls_back_to_its_bytes() {
    let vocabulary = on_characters(&["c", "a", "f", "é", "ca"]);
    let tokens = encode(&vocabulary, "café".as_bytes());
    assert_eq!(texts(&vocabulary, &tokens), ["ca", "f", "é"]);
    // "ü" is no text, so its two bytes fall back, and do not merge.
    let tokens = encode(&vocabulary, "cüa".as_bytes());
    assert_eq!(
        tokens,
        [TokenId::new(256), TokenId::new(0xC3), TokenId::new(0xBC), TokenId::new(257)]
    );
}

#[test]
fn a_character_is_a_byte_and_at_most_three_continuation_bytes() {
    // A text of a lead byte and four continuation bytes is never a
    // character: the fifth byte starts one of its own.
    let vocabulary = on_characters(&["\u{10348}", "a"]);
    let gothic = "\u{10348}".as_bytes();
    assert_eq!(encode(&vocabulary, gothic), [TokenId::new(256)]);
    let mut longer = gothic.to_vec();
    longer.push(0x80);
    assert_eq!(encode(&vocabulary, &longer), [TokenId::new(256), TokenId::new(0x80)]);
    // Bytes that are not UTF-8 are characters too: continuation bytes at
    // the start, and a byte that is not ASCII after an "a".
    assert_eq!(
        encode(&vocabulary, &[0x80, 0x81, b'a', 0x82]),
        [TokenId::new(0x80), TokenId::new(0x81), TokenId::new(b'a'.into()), TokenId::new(0x82)]
    );
}

#[test]
fn decoding_writes_the_bytes_of_every_token() {
    let mut entries: Vec<Entry> = (0..=u8::MAX).map(Entry::Byte).collect();
    entries.push(Entry::Text { bytes: b"hello".to_vec(), rank: Rank::new(0) });
    entries.push(Entry::Special(b"<s>".to_vec()));
    entries.push(Entry::Special(Vec::new()));
    let vocabulary = Vocabulary::new(entries, Start::Characters, Shortcut::Never).unwrap();
    let tokens = [257, 256, 258, 0x21, 256].map(TokenId::new);
    assert_eq!(decode(&vocabulary, &tokens).unwrap(), b"<s>hello!hello");
    assert_eq!(decode(&vocabulary, &[]).unwrap(), b"");
}

#[test]
fn a_token_the_vocabulary_does_not_have_cannot_be_decoded() {
    let vocabulary = on_bytes(&[], Shortcut::Never);
    let tokens = [TokenId::new(3), TokenId::new(256), TokenId::new(9)];
    let error = decode(&vocabulary, &tokens).unwrap_err();
    assert_eq!(error, DecodeError { position: 1, token: TokenId::new(256), count: 256 });
    assert_eq!(
        error.to_string(),
        "token 256 at position 1 is not one of the 256 tokens of the vocabulary"
    );
}

#[test]
fn the_total_decoding_gives_no_bytes_for_a_token_the_vocabulary_does_not_have() {
    let vocabulary = on_bytes(&[b"hello"], Shortcut::Never);
    let tokens = [0x21, 256, 257, 0x21, u32::MAX, 256].map(TokenId::new);
    assert_eq!(decode_total(&vocabulary, &tokens), b"!hello!hello");
    let known = [256, 0x3F].map(TokenId::new);
    assert_eq!(decode_total(&vocabulary, &known), decode(&vocabulary, &known).unwrap());
}

#[test]
fn decoding_what_was_encoded_gives_every_byte_string_back() {
    let text = PARAGRAPHS.as_bytes();
    let vocabularies = [
        train_on_bytes(text, 400, Shortcut::Never).vocabulary,
        train_on_bytes(text, 512, Shortcut::WholePiece).vocabulary,
        train_on_characters(text, 512).vocabulary,
    ];
    for vocabulary in &vocabularies {
        for sample in samples() {
            let tokens = encode(vocabulary, &sample);
            assert_eq!(decode(vocabulary, &tokens).unwrap(), sample);
        }
    }
}

#[test]
fn a_trained_vocabulary_encodes_its_text_in_fewer_tokens_than_bytes() {
    let text = PARAGRAPHS.as_bytes();
    let trained = train_on_bytes(text, 512, Shortcut::Never);
    assert_eq!(trained.vocabulary.token_count(), 512);
    let tokens = encode(&trained.vocabulary, text);
    assert!(tokens.len() * 2 < text.len(), "{} tokens for {} bytes", tokens.len(), text.len());
    // Every text of a trained vocabulary is made by its merges.
    for (index, entry) in trained.vocabulary.entries().iter().enumerate() {
        assert_eq!(
            encode(&trained.vocabulary, entry.bytes()),
            [TokenId::from_index(index).unwrap()]
        );
    }
}
