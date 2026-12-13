//! The comparison of two models' scores, position by position.

use super::*;
use crate::integer::{Fraction, IntegerModel, QuantiseOptions};
use crate::model::TokenId;
use crate::testing::random_model;

/// The agreement of one position.
fn one(float: &[f32], integer: &[i64], next: Option<TokenId>) -> Agreement {
    let mut agreement = Agreement::default();
    Comparer::new().compare(&mut agreement, float, integer, Fraction(0), next);
    agreement
}

#[test]
fn the_float_choice_counts_among_the_first_five_integer_scores() {
    let float = [0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 0.0];
    // The float choice, token 3, is the integer pass's own choice.
    let agreement = one(&float, &[1, 2, 0, 7, 0, 0, 0, 0], None);
    assert_eq!((agreement.same_choice, agreement.float_choice_in_top), (1, 1));
    // Fifth: four integer scores are greater.
    let agreement = one(&float, &[5, 6, 7, 4, 8, 0, 0, 0], None);
    assert_eq!((agreement.same_choice, agreement.float_choice_in_top), (0, 1));
    // Sixth: five are greater.
    let agreement = one(&float, &[5, 6, 7, 4, 8, 9, 0, 0], None);
    assert_eq!((agreement.same_choice, agreement.float_choice_in_top), (0, 0));
}

#[test]
fn a_tie_ranks_the_earlier_token_first() {
    let float = [0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 0.0];
    // Token 5 ties with the four before it and one after: four rank before it.
    let agreement = one(&float, &[4, 4, 4, 4, 0, 4, 4], None);
    assert_eq!(agreement.float_choice_in_top, 1);
    // Five tie before it.
    let agreement = one(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0], &[4, 4, 4, 4, 4, 4, 4], None);
    assert_eq!(agreement.float_choice_in_top, 0);
    // And the float choice is its own first greatest.
    let agreement = one(&[1.0, 1.0, 0.0], &[3, 3, 0], None);
    assert_eq!(agreement.same_choice, 1);
}

#[test]
fn equal_distributions_diverge_by_nothing_and_lose_alike() {
    let agreement = one(&[0.0, 1.0, 2.0], &[0, 1, 2], TokenId::from_index(1));
    assert!(agreement.divergence.abs() < 1e-12, "{}", agreement.divergence);
    let (float, integer) = agreement.mean_losses();
    assert!((float - integer).abs() < 1e-12 && float > 0.0);
    assert_eq!(agreement.predicted, 1);
}

#[test]
fn merging_adds_the_counts_and_keeps_the_larger_divergence() {
    let first = one(&[0.0, 5.0], &[5, 0], TokenId::from_index(0));
    let second = one(&[0.0, 5.0], &[0, 5], None);
    let both = first.merged(&second);
    assert_eq!((both.positions, both.same_choice, both.predicted), (2, 1, 1));
    assert_eq!(both.float_choice_in_top, 2);
    assert_eq!(both.largest_divergence, first.largest_divergence.max(second.largest_divergence));
    assert!((both.divergence - first.divergence - second.divergence).abs() < 1e-12);
}

#[test]
fn a_comparer_measures_what_teacher_forcing_measures() {
    let model = random_model(3);
    let integer = IntegerModel::quantise(&model, QuantiseOptions::DEFAULT).expect("fits");
    let sequences: Vec<Vec<TokenId>> = [[1_u32, 4, 7, 2, 9], [3, 3, 8, 0, 5]]
        .iter()
        .map(|ids| ids.iter().map(|&id| TokenId::new(id)).collect())
        .collect();
    let forced = teacher_forced(&model, &integer, &sequences).expect("fits");
    assert_eq!(forced.positions, 10);
    assert!(forced.float_choice_in_top >= forced.same_choice);
    let mut by_hand = Agreement::default();
    let mut comparer = Comparer::new();
    for sequence in &sequences {
        let mut float = crate::FloatForward::new(&model);
        let mut forward = crate::integer::IntegerForward::new(&integer);
        for (position, &token) in sequence.iter().enumerate() {
            let float_scores = float.step(token).expect("fits").to_vec();
            let integer_scores = forward.step(token).expect("fits");
            let next = sequence.get(position + 1).copied();
            let logits = integer.options().logits;
            comparer.compare(&mut by_hand, &float_scores, integer_scores, logits, next);
        }
    }
    by_hand.magnitudes = forced.magnitudes;
    assert_eq!(by_hand, forced);
}
