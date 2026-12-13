//! Vocabularies whose pairs are a list of merges, as a Hugging Face BPE
//! has them.

use std::collections::HashMap;

use super::super::specification::{self, merged};
use super::super::vocabulary::check_merge_count;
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
fn a_listed_pair_is_ranked_by_its_place_and_not_by_the_text_it_makes() {
    // "bab" is made by two merges, at places 0 and 2, with "ba" between:
    // ranked by its text, "ba" and "b" would merge before "b" and "a" a
    // second time; ranked by its place, the pair waits behind them.
    let entries = bytes_and(&[b"ba", b"bab", b"ab"]);
    let merges = [(byte(b'b'), text(2)), (byte(b'b'), byte(b'a')), (text(0), byte(b'b'))];
    let listed = Vocabulary::with_merges(entries, Start::Bytes, Shortcut::Never, &merges)
        .expect("a text may be made by two merges");
    assert_eq!(listed.ranked_pair(text(0), byte(b'b')), Some((Rank::new(2), text(1))));
    assert_eq!(listed.ranked_pair(byte(b'b'), text(2)), Some((Rank::new(0), text(1))));
    assert_eq!(specification::encode(&listed, b"baba"), [text(0), text(0)]);
    let by_text = merged(specification::start(&listed, b"baba"), |left, right| {
        let made = listed.pair(left, right)?;
        let first = merges.iter().position(|&merge| listed.pair(merge.0, merge.1) == Some(made));
        Some((first.expect("a listed text"), made))
    });
    assert_eq!(by_text, [text(1), byte(b'a')], "the rule of tiktoken would differ");
    assert_eq!(specification::encode(&listed, b"bab"), [text(1)]);
}

#[test]
fn a_listed_merge_may_come_before_the_merge_that_makes_its_part() {
    // "a" and "bc" make "abc" at place 0, before "bc" is made at place 1:
    // the pair waits for its part, and then merges before "c" and "d".
    let entries = bytes_and(&[b"abc", b"bc", b"cd"]);
    let new = |merges: &[(TokenId, TokenId)]| {
        Vocabulary::with_merges(entries.clone(), Start::Bytes, Shortcut::Never, merges)
            .expect("a merge may come before its part")
    };
    let early = new(&[(byte(b'a'), text(1)), (byte(b'b'), byte(b'c')), (byte(b'c'), byte(b'd'))]);
    assert_eq!(specification::encode(&early, b"abcd"), [text(0), byte(b'd')]);
    // With "c" and "d" before "b" and "c", the part is never made.
    let late = new(&[(byte(b'a'), text(1)), (byte(b'c'), byte(b'd')), (byte(b'b'), byte(b'c'))]);
    assert_eq!(specification::encode(&late, b"abcd"), [byte(b'a'), byte(b'b'), text(2)]);
    assert_eq!(specification::encode(&late, b"abc"), [text(0)]);
}

#[test]
fn a_pair_is_listed_once_and_the_merges_fit_the_ranks() {
    let entries = bytes_and(&[b"ab"]);
    let repeated = Vocabulary::with_merges(
        entries,
        Start::Bytes,
        Shortcut::Never,
        &[(byte(b'a'), byte(b'b')), (byte(b'a'), byte(b'b'))],
    )
    .unwrap_err();
    assert_eq!(repeated, VocabularyError::RepeatedMerge { merge: 1, first: 0 });
    assert_eq!(repeated.to_string(), "merge 1 names the two tokens of merge 0 again");
    let ranks = usize::try_from(u64::from(u32::MAX) + 1).expect("a 64-bit target");
    assert_eq!(check_merge_count(ranks), Ok(()));
    assert_eq!(check_merge_count(0), Ok(()));
    let error = check_merge_count(ranks + 1).unwrap_err();
    assert_eq!(error, VocabularyError::TooManyMerges { count: ranks + 1 });
    assert_eq!(
        error.to_string(),
        format!("{} merges are more than there are ranks, {ranks}", ranks + 1)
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
