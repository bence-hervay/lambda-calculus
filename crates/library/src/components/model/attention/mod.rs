//! One head of attention: every position scores every position, and a
//! rule of selection decides what it receives from them.
//!
//! A [`Head`] holds three matrices that project every position of a
//! sequence to its query, its key and its value. The scores of a position
//! are the exact dot products of its query with every key
//! ([`scores`](Attention::scores)), integers of twice the scale that are
//! never rounded. The rule is a parameter of
//! [`attention_with`](Attention::attention_with), of the type
//! [`Selection`], and there are two:
//!
//! * [`select_hard`](Attention::select_hard): the value of the position
//!   with the greatest score, the first of several. It is exact, costs a
//!   comparison a position, and computes only the value rows it selects;
//! * [`select_normalised`](Attention::select_normalised): every score's
//!   positive part over the sum of them, rounded once at the scale, zero
//!   where the sum is zero; the values weighted by them and added up
//!   exactly, every entry rounded once.
//!
//! There is no softmax: an exponential is a series that a term would have
//! to sum to some precision on every score, and the hard rule is the limit
//! of a softmax whose scores are scaled up without bound. There is no layer
//! norm either: it divides by a square root, which costs a search, and with
//! integers that cannot overflow there is no range to keep the numbers in.
//!
//! Unmasked, a position attends to every position, its own and the later
//! ones included. A decoder masks the later ones:
//! [`attention_causal_hard`](Attention::attention_causal_hard) and
//! [`attention_causal_normalised`](Attention::attention_causal_normalised)
//! let every position choose among itself and the positions before it, so
//! that what it receives does not depend on anything after it. The mask
//! cuts row `i` of the scores to its first `i + 1` entries
//! ([`causal_scores`](Attention::causal_scores)) before the rule reads
//! it; both rules walk the values with the scores and stop where the
//! scores stop, so the scores against later positions are never computed
//! and their values never read. The mask is a way for the head to attend,
//! not a rule: a rule of selection is handed a row of scores against every
//! position, while under the mask the rows are of every length from one
//! to `T`.
//!
//! ```
//! use lambda_library::number::Integer;
//! use lambda_library::{HeadWeights, StandardLibrary};
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let units = |rows: [[i64; 2]; 2]| rows.map(|row| row.map(Integer::from));
//! // At scale 4, where 16 is one: the query reads the first entry of a
//! // position, the key the second, and the value is the position itself.
//! let head = HeadWeights {
//!     query: [[16, 0]].map(|row| row.map(Integer::from)),
//!     key: [[0, 16]].map(|row| row.map(Integer::from)),
//!     value: units([[16, 0], [0, 16]]),
//! };
//! let store = library.store_mut();
//! let attended = components
//!     .model
//!     .attention
//!     .attention_hard::<4, 2, 2, 1>()
//!     .apply_to(4, store)
//!     .apply_to(head, store)
//!     .apply_to(units([[16, -8], [4, 20]]), store);
//! // Both queries are positive, so both positions take the value of the
//! // greater key, the second position's.
//! assert_eq!(attended.reference(), Ok(&units([[4, 20], [4, 20]])));
//! assert_eq!(library.evaluate(attended.term(), Fuel::steps(100_000)), Ok(units([[4, 20], [4, 20]])));
//! ```
//!
//! What lost: rounding the scores to the scale before selecting, which
//! costs a shift a score and changes neither rule except by making ties;
//! and, in the normalised rule's sum, multiplying by a weight inside the
//! walk over the entries of its row, which reads the weight again for
//! every entry: 150 beta-steps more on a normalised pass of the reversal
//! model.

pub(crate) mod head;
pub(crate) mod native;
#[cfg(test)]
mod tests;

pub use self::head::{Head, HeadWeights};
use self::native::Mask;
use crate::component_group;
use crate::components::{ComponentGroup, Naming};
use crate::library::Library;
use crate::number::Integer;
use crate::reference::native::{binary, curried, ternary, unary};
use crate::reference::{ReferenceOverflow, Specified, Supply};
use crate::typed::{Church, Fixed, Function, Function2, Function3, Function4, List, Matrix};
use crate::typed::{Signed, TermType, Vector};

/// A rule of selection: from the scale, a position's scores against every
/// position and the values of every position, the row the position
/// receives.
pub type Selection<const S: usize, const T: usize, const D: usize> =
    Function3<Church, Vector<Signed, T>, Matrix<Fixed<S>, T, D>, Vector<Fixed<S>, D>>;

component_group! {
    /// One head of attention.
    pub struct Attention {
        family: "model",
        group: "attention",
        names: Naming::Prefixed(&["model"]),
        definitions: include_str!("definitions.lam"),
    }

    /// `model_scores queries keys`: entry `(i, j)` is the exact dot product
    /// of query `i` and key `j`, at twice the scale.
    scores[S = 4, T = 2, K = 1] = "model_scores":
        Function2<Matrix<Fixed<S>, T, K>, Matrix<Fixed<S>, T, K>, Matrix<Signed, T, T>>
        => binary(|queries: [[Integer; K]; T], keys: [[Integer; K]; T]| {
            native::scores(&queries, &keys)
        });

    /// `model_select_hard s scores values`: the row of the values at the
    /// first greatest score. At least one position.
    select_hard[S = 4, T = 2, D = 2] = "model_select_hard": Selection<S, T, D>
        => ternary(|_scale: u64, scores: [Integer; T], values: [[Integer; D]; T]| {
            native::select_hard(&scores, &values)
        });

    /// `model_select_normalised s scores values`: the values weighted by
    /// the positive parts of the scores over their sum. At least one
    /// position.
    select_normalised[S = 4, T = 2, D = 2] = "model_select_normalised": Selection<S, T, D>
        => ternary(|scale: u64, scores: [Integer; T], values: [[Integer; D]; T]| {
            native::select_normalised(scale, &scores, &values)
        });

    /// `model_attend_with select s scores values`: for every row of the
    /// scores, the row `select` chooses from the values.
    attend_with[S = 4, T = 2, D = 2] = "model_attend_with":
        Function4<
            Selection<S, T, D>,
            Church,
            Matrix<Signed, T, T>,
            Matrix<Fixed<S>, T, D>,
            Matrix<Fixed<S>, T, D>,
        >
        => curried(
            |select: <Selection<S, T, D> as TermType>::Value,
             scale: u64,
             scores: [[Integer; T]; T],
             values: [[Integer; D]; T]| {
                let mut received = Vec::with_capacity(T);
                for row in scores {
                    received.push(select(scale)?(row)?(values.clone())?);
                }
                Ok::<_, ReferenceOverflow>(
                    <[[Integer; D]; T]>::try_from(received)
                        .unwrap_or_else(|_| unreachable!("one row a position")),
                )
            },
        ),
        checked with selections;

    /// `model_causal_scores scores`: row `i` of the scores cut to its first
    /// `i + 1` entries, the scores against the position and the ones
    /// before it.
    causal_scores[T = 3] = "model_causal_scores":
        Function<Matrix<Signed, T, T>, Vector<List<Signed>, T>>
        => unary(|scores: [[Integer; T]; T]| native::causal_scores(&scores));

    /// `model_attention_with select s head sequence`: what `select` gives
    /// every position of the sequence.
    attention_with[S = 4, T = 2, D = 2, K = 1] = "model_attention_with":
        Function4<
            Selection<S, T, D>,
            Church,
            Head<S, D, K>,
            Matrix<Fixed<S>, T, D>,
            Matrix<Fixed<S>, T, D>,
        >
        => curried(
            |select: <Selection<S, T, D> as TermType>::Value,
             scale: u64,
             head: HeadWeights<D, K>,
             sequence: [[Integer; D]; T]| {
                let rule = |scores: &[Integer], values: &[[Integer; D]]| {
                    select(scale)?(all_positions(scores))?(all_positions(values))
                };
                native::attention(rule, Mask::Unmasked, scale, &head, &sequence)
            },
        ),
        checked with selections;

    /// `model_attention_hard s head sequence`: the head with the hard rule.
    attention_hard[S = 4, T = 2, D = 2, K = 1] = "model_attention_hard":
        Function3<Church, Head<S, D, K>, Matrix<Fixed<S>, T, D>, Matrix<Fixed<S>, T, D>>
        => ternary(|scale: u64, head: HeadWeights<D, K>, sequence: [[Integer; D]; T]| {
            let rule = |scores: &[Integer], values: &[[Integer; D]]| {
                Ok(native::select_hard(scores, values))
            };
            native::attention(rule, Mask::Unmasked, scale, &head, &sequence)
        });

    /// `model_attention_normalised s head sequence`: the head with the
    /// normalised rule.
    attention_normalised[S = 4, T = 2, D = 2, K = 1] = "model_attention_normalised":
        Function3<Church, Head<S, D, K>, Matrix<Fixed<S>, T, D>, Matrix<Fixed<S>, T, D>>
        => ternary(|scale: u64, head: HeadWeights<D, K>, sequence: [[Integer; D]; T]| {
            let rule = |scores: &[Integer], values: &[[Integer; D]]| {
                Ok(native::select_normalised(scale, scores, values))
            };
            native::attention(rule, Mask::Unmasked, scale, &head, &sequence)
        });

    /// `model_attention_causal_hard s head sequence`: the head with the
    /// hard rule, every position choosing among itself and the positions
    /// before it.
    attention_causal_hard[S = 4, T = 3, D = 2, K = 1] = "model_attention_causal_hard":
        Function3<Church, Head<S, D, K>, Matrix<Fixed<S>, T, D>, Matrix<Fixed<S>, T, D>>
        => ternary(|scale: u64, head: HeadWeights<D, K>, sequence: [[Integer; D]; T]| {
            let rule = |scores: &[Integer], values: &[[Integer; D]]| {
                Ok(native::select_hard(scores, values))
            };
            native::attention(rule, Mask::Causal, scale, &head, &sequence)
        });

    /// `model_attention_causal_normalised s head sequence`: the head with
    /// the normalised rule, every position weighing itself and the
    /// positions before it.
    attention_causal_normalised[S = 4, T = 3, D = 2, K = 1] =
        "model_attention_causal_normalised":
        Function3<Church, Head<S, D, K>, Matrix<Fixed<S>, T, D>, Matrix<Fixed<S>, T, D>>
        => ternary(|scale: u64, head: HeadWeights<D, K>, sequence: [[Integer; D]; T]| {
            let rule = |scores: &[Integer], values: &[[Integer; D]]| {
                Ok(native::select_normalised(scale, scores, values))
            };
            native::attention(rule, Mask::Causal, scale, &head, &sequence)
        });
}

/// The scores or the values of every position, as the array a rule handed
/// to a component as an argument takes.
///
/// # Panics
///
/// Panics unless there is one a position: such a rule is only ever handed
/// the scores of an unmasked head.
pub(in crate::components::model) fn all_positions<E: Clone, const T: usize>(
    entries: &[E],
) -> [E; T] {
    <[E; T]>::try_from(entries.to_vec())
        .unwrap_or_else(|_| unreachable!("an unmasked head looks at every position"))
}

/// The rules [`attention_with`](Attention::attention_with) is checked
/// with: both of the group's.
pub(in crate::components::model) fn selections(
    library: &mut Library,
) -> Supply<(Specified<Selection<4, 2, 2>>,)> {
    let attention = Attention::bind(library)?;
    Ok(vec![(attention.select_hard(),), (attention.select_normalised(),)])
}
