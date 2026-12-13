//! Vocabularies whose pairs are a list of merges, as a Hugging Face BPE
//! has them.

use std::collections::HashMap;

use super::super::specification::{self, merged};
use super::super::{Entry, Pairs, Rank, Shortcut, Start, TokenId, Vocabulary, VocabularyError};
use super::trainer::{PARAGRAPHS, train_on_bytes};
use super::{bytes_and, samples};

/// The token of the byte `byte`, in a vocabulary made by [`bytes_and`].
fn byte(byte: u8) -> TokenId {
    TokenId::new(u32::from(byte))
}

/// The tokens after the bytes, in a vocabulary made by [`bytes_and`].
fn text(number: u32) -> TokenId {
    TokenId::new(256 + number)
}

#[test]
fn only_the_listed_pairs_merge() {
    // "he" first, then "th", then "the" from "th" and "e": "t" and "he"
    // also make "the", but are not listed.
    let entries = bytes_and(&[b"he", b"th", b"the"]);
    let merges = [(byte(b'h'), byte(b'e')), (byte(b't'), byte(b'h')), (text(1), byte(b'e'))];
    let entries = with_ranks(entries, &[(text(0), 0), (text(1), 1), (text(2), 2)]);
    let listed = Vocabulary::with_merges(entries.clone(), Start::Bytes, Shortcut::Never, &merges)
        .expect("a vocabulary");
    let splits = Vocabulary::new(entries, Start::Bytes, Shortcut::Never).expect("a vocabulary");
    assert_eq!((listed.pairs_from(), splits.pairs_from()), (Pairs::Listed, Pairs::Splits));
    assert_eq!(listed.pair_count(), 3);
    assert_eq!(listed.pair(byte(b't'), text(0)), None);
    assert_eq!(splits.pair(byte(b't'), text(0)), Some(text(2)));
    assert_eq!(specification::encode(&listed, b"the"), [byte(b't'), text(0)]);
    assert_eq!(specification::encode(&splits, b"the"), [text(2)]);
    assert_eq!(specification::encode(&listed, b"th"), [text(1)]);
}

/// `entries` with the ranks of some texts changed, and every other text
/// ranked after them.
fn with_ranks(mut entries: Vec<Entry>, ranks: &[(TokenId, u32)]) -> Vec<Entry> {
    let after = ranks.len() as u32;
    for entry in &mut entries {
        if let Entry::Text { rank, .. } = entry {
            *rank = Rank::new(after);
        }
    }
    for &(token, number) in ranks {
        if let Entry::Text { rank, .. } = &mut entries[token.index()] {
            *rank = Rank::new(number);
        }
    }
    entries
}

#[test]
fn a_listed_vocabulary_merges_as_the_list_does() {
    let trained = train_on_bytes(PARAGRAPHS.as_bytes(), 600, Shortcut::Never);
    let vocabulary = &trained.vocabulary;
    let merges: Vec<(TokenId, TokenId)> = trained
        .merges
        .iter()
        .map(|merge| {
            (vocabulary.text(&merge.left).unwrap(), vocabulary.text(&merge.right).unwrap())
        })
        .collect();
    let listed = Vocabulary::with_merges(
        vocabulary.entries().to_vec(),
        Start::Bytes,
        Shortcut::Never,
        &merges,
    )
    .expect("the trained merges make a vocabulary");
    let positions: HashMap<(TokenId, TokenId), (usize, TokenId)> = merges
        .iter()
        .enumerate()
        .map(|(position, &(left, right))| {
            ((left, right), (position, listed.pair(left, right).unwrap()))
        })
        .collect();
    for sample in samples() {
        let by_list = merged(specification::start(&listed, &sample), |left, right| {
            positions.get(&(left, right)).copied()
        });
        assert_eq!(specification::encode(&listed, &sample), by_list, "{sample:?}");
    }
}

#[test]
fn a_merge_must_join_texts_into_a_text() {
    let mut entries = bytes_and(&[b"ab"]);
    entries.push(Entry::Special(b"<s>".to_vec()));
    let new = |merges: &[(TokenId, TokenId)]| {
        Vocabulary::with_merges(entries.clone(), Start::Bytes, Shortcut::Never, merges)
    };
    assert!(new(&[(byte(b'a'), byte(b'b'))]).is_ok());
    let special = new(&[(byte(b'a'), byte(b'b')), (text(1), byte(b'a'))]).unwrap_err();
    assert_eq!(special, VocabularyError::MergeOfNoText { merge: 1, token: text(1) });
    assert_eq!(special.to_string(), "merge 1 joins token 257, which is no text");
    let missing = new(&[(byte(b'a'), text(9))]).unwrap_err();
    assert_eq!(missing, VocabularyError::MergeOfNoText { merge: 0, token: text(9) });
    let nothing = new(&[(byte(b'b'), byte(b'a'))]).unwrap_err();
    assert_eq!(nothing, VocabularyError::MergeMakesNoText { merge: 0 });
    assert_eq!(nothing.to_string(), "the texts of merge 0, one after the other, are no text");
}

#[test]
fn no_text_is_made_twice_and_the_texts_ranks_follow_the_list() {
    let entries = bytes_and(&[b"ab", b"abc", b"bc"]);
    let new = |merges: &[(TokenId, TokenId)]| {
        Vocabulary::with_merges(entries.clone(), Start::Bytes, Shortcut::Never, merges)
    };
    let twice =
        new(&[(byte(b'a'), byte(b'b')), (text(0), byte(b'c')), (byte(b'a'), text(2))]).unwrap_err();
    assert_eq!(twice, VocabularyError::MadeTwice { merge: 2, token: text(1), first: 1 });
    assert_eq!(twice.to_string(), "merge 2 makes token 257, which merge 1 makes");
    let repeated = new(&[(byte(b'a'), byte(b'b')), (byte(b'a'), byte(b'b'))]).unwrap_err();
    assert_eq!(repeated, VocabularyError::MadeTwice { merge: 1, token: text(0), first: 0 });
    // "bc" has rank 258, after "abc"'s 257.
    let backwards = new(&[(byte(b'b'), byte(b'c')), (byte(b'a'), text(2))]).unwrap_err();
    let expected = VocabularyError::MergeOutOfOrder {
        merge: 1,
        rank: Rank::new(257),
        previous: Rank::new(258),
    };
    assert_eq!(backwards, expected);
    assert_eq!(
        backwards.to_string(),
        "merge 1 makes a text of rank 257, which is not after rank 258 of the merge before it"
    );
}

#[test]
fn a_listed_vocabulary_is_checked_as_any_other_first() {
    let error =
        Vocabulary::with_merges(bytes_and(&[b"ab", b"ab"]), Start::Bytes, Shortcut::Never, &[])
            .unwrap_err();
    assert_eq!(error, VocabularyError::RepeatedText { token: text(1), first: text(0) });
    let empty = Vocabulary::with_merges(bytes_and(&[b"ab"]), Start::Bytes, Shortcut::Never, &[])
        .expect("a vocabulary without merges");
    assert_eq!((empty.pair_count(), empty.pairs_from()), (0, Pairs::Listed));
    assert_eq!(specification::encode(&empty, b"ab"), [byte(b'a'), byte(b'b')]);
}
