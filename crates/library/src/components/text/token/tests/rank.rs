use super::super::rank::check_count;
use super::super::{Rank, ScoreError, TokenId};

fn numbers(ranks: &[Rank]) -> Vec<u32> {
    ranks.iter().map(|rank| rank.get()).collect()
}

#[test]
fn the_highest_score_has_the_least_rank_and_equal_scores_share_one() {
    let ranks = Rank::dense_from_scores(&[-3.0, 0.5, -3.0, -1.25, 0.5, -7.0]).unwrap();
    assert_eq!(numbers(&ranks), [2, 0, 2, 1, 0, 3]);
}

#[test]
fn ranks_from_scores_compare_as_numbers() {
    let ranks =
        Rank::dense_from_scores(&[0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::MIN_POSITIVE])
            .unwrap();
    assert_eq!(numbers(&ranks), [2, 2, 0, 3, 1]);
    assert_eq!(Rank::dense_from_scores(&[]), Ok(Vec::new()));
}

#[test]
fn a_score_that_is_not_a_number_has_no_rank() {
    let error = Rank::dense_from_scores(&[1.0, 2.0, f32::NAN, f32::NAN]).unwrap_err();
    assert_eq!(error, ScoreError::NotANumber { token: TokenId::new(2) });
    assert_eq!(error.to_string(), "the score of token 2 is not a number");
}

#[test]
fn there_are_no_more_ranks_than_token_numbers() {
    let tokens = usize::try_from(u64::from(u32::MAX) + 1).expect("a 64-bit host");
    assert_eq!(check_count(tokens), Ok(()));
    let error = check_count(tokens + 1).unwrap_err();
    assert_eq!(error, ScoreError::TooManyScores { count: tokens + 1 });
    assert_eq!(
        error.to_string(),
        "4294967297 scores are more than there are token numbers, 4294967296"
    );
}
