use super::super::{Merge, MergesError, Rank, Shortcut};
use super::on_bytes;
use super::trainer::{PARAGRAPHS, train_on_bytes, train_on_characters};

fn merge(left: &str, right: &str) -> Merge {
    Merge { left: left.as_bytes().to_vec(), right: right.as_bytes().to_vec() }
}

#[test]
fn the_merges_a_vocabulary_was_trained_by_agree_with_its_ranks() {
    let text = PARAGRAPHS.as_bytes();
    for trained in [train_on_bytes(text, 512, Shortcut::Never), train_on_characters(text, 512)] {
        assert!(trained.merges.len() > 200);
        assert_eq!(trained.vocabulary.check_merges(&trained.merges), Ok(()));
    }
}

#[test]
fn a_merge_joins_two_texts_into_a_third() {
    let vocabulary = on_bytes(&[b"ab", b"abc"], Shortcut::Never);
    assert_eq!(vocabulary.check_merges(&[merge("a", "b"), merge("ab", "c")]), Ok(()));
    let error = vocabulary.check_merges(&[merge("a", "b"), merge("abc", "d")]).unwrap_err();
    assert_eq!(error, MergesError::NotAText { merge: 1, bytes: b"abcd".to_vec() });
    assert_eq!(error.to_string(), "merge 1: \"abcd\" is no text");
    let error = vocabulary.check_merges(&[merge("a", "bc")]).unwrap_err();
    assert_eq!(error, MergesError::NotAText { merge: 0, bytes: b"bc".to_vec() });
}

#[test]
fn a_merges_list_makes_its_texts_in_the_order_of_their_ranks() {
    let vocabulary = on_bytes(&[b"ab", b"abc", b"abcab"], Shortcut::Never);
    let merges = [merge("a", "b"), merge("ab", "c"), merge("abc", "ab"), merge("ab", "c")];
    let error = vocabulary.check_merges(&merges).unwrap_err();
    // A pair named twice makes its text twice, out of order.
    assert_eq!(
        error,
        MergesError::OutOfOrder { merge: 3, rank: Rank::new(257), previous: Rank::new(258) }
    );
    let vocabulary = on_bytes(&[b"ab"], Shortcut::Never);
    let error = vocabulary.check_merges(&[merge("a", "b"), merge("a", "b")]).unwrap_err();
    assert_eq!(
        error,
        MergesError::OutOfOrder { merge: 1, rank: Rank::new(256), previous: Rank::new(256) }
    );
    assert_eq!(
        error.to_string(),
        "merge 1 makes a text of rank 256, which is not after rank 256 of the merge before it"
    );
}

#[test]
fn a_pair_the_list_does_not_name_can_make_the_ranks_disagree() {
    // "bc" ranks before "ab", and the list makes "abc" only of "ab" and
    // "c": by the list "abc" stays "a" "bc", by the ranks it is "abc".
    let vocabulary = on_bytes(&[b"bc", b"ab", b"abc"], Shortcut::Never);
    let merges = [merge("b", "c"), merge("a", "b"), merge("ab", "c")];
    let error = vocabulary.check_merges(&merges).unwrap_err();
    let token = |bytes: &[u8]| vocabulary.text(bytes).unwrap();
    assert_eq!(
        error,
        MergesError::Disagrees {
            token: token(b"abc"),
            by_list: vec![token(b"a"), token(b"bc")],
            by_ranks: vec![token(b"abc")],
        }
    );
    assert_eq!(
        error.to_string(),
        "the text of token 258 is encoded as [97, 256] by the list and as [258] by the ranks"
    );
}
