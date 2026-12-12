//! The layers of a transformer: what a token becomes on the way in, the
//! linear maps and the rectifier between, and the token chosen on the way
//! out.
//!
//! Numbers are [`Fixed`] of scale `S`, and a sequence of `T` positions of
//! width `D` is a `Matrix<Fixed<S>, T, D>`, a row a position. Every
//! product is exact in integers and every dot product is rounded once, as
//! [`fixed_matrix_apply`](crate::Matrices::fixed_apply) rounds it; nothing
//! else rounds. The functions that multiply take the scale first, as a
//! Church numeral that has to be the `S` of the type.
//!
//! * [`embed`](Layers::embed) reads every token's row out of a table
//!   ([`trie_from_rows`](crate::Tries::from_rows), so a token costs a few
//!   steps a bit of its number) and adds the row of its position;
//! * [`project`](Layers::project) and [`linear`](Layers::linear) apply a
//!   matrix to every row, the second with a bias;
//! * [`positive_part`](Layers::positive_part) is the rectifier and
//!   [`residual`](Layers::residual) adds what a sublayer computed to what
//!   it was given;
//! * [`unembed`](Layers::unembed) gives every position the token whose
//!   row of the unembedding scores highest, the argmax of the exact
//!   logits.
//!
//! What lost: rounding the logits before the argmax, which costs a shift
//! an entry and can only turn an order into a tie; and applying
//! `integer_matrix_apply weights` to each position inside the walk over
//! them, which makes the weights into multipliers again for every
//! position: about a sixteenth more on a pass of the reversal model,
//! measured when the choice was made.

pub(crate) mod native;
#[cfg(test)]
pub(super) mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::number::{Integer, Natural};
use crate::reference::native::{binary, curried, ternary, unary};
use crate::typed::number::Binary;
use crate::typed::{Church, Fixed, Function, Function2, Function3, Function4, Matrix, Vector};

component_group! {
    /// The layers a transformer is made of.
    pub struct Layers {
        family: "model",
        group: "layer",
        names: Naming::Prefixed(&["model"]),
        definitions: include_str!("definitions.lam"),
    }

    /// `model_embed table positions tokens`: row `t` of the table for every
    /// token `t`, the zero row for a token past its end, plus the row of
    /// the token's position.
    embed[S = 4, V = 3, T = 2, D = 2] = "model_embed":
        Function3<
            Matrix<Fixed<S>, V, D>,
            Matrix<Fixed<S>, T, D>,
            Vector<Binary, T>,
            Matrix<Fixed<S>, T, D>,
        >
        => ternary(|table: [[Integer; D]; V], positions: [[Integer; D]; T], tokens: [Natural; T]| {
            native::embed(&table, &positions, &tokens)
        });

    /// `model_project s weights sequence`: `W x` for every row `x`, every
    /// entry rounded once.
    project[S = 4, O = 2, I = 2, T = 2] = "model_project":
        Function3<Church, Matrix<Fixed<S>, O, I>, Matrix<Fixed<S>, T, I>, Matrix<Fixed<S>, T, O>>
        => ternary(|scale: u64, weights: [[Integer; I]; O], sequence: [[Integer; I]; T]| {
            native::project(scale, &weights, &sequence)
        });

    /// `model_linear s weights bias sequence`: `W x + b` for every row `x`,
    /// the bias added to the rounded product.
    linear[S = 4, O = 2, I = 2, T = 2] = "model_linear":
        Function4<
            Church,
            Matrix<Fixed<S>, O, I>,
            Vector<Fixed<S>, O>,
            Matrix<Fixed<S>, T, I>,
            Matrix<Fixed<S>, T, O>,
        >
        => curried(
            |scale: u64, weights: [[Integer; I]; O], bias: [Integer; O], sequence: [[Integer; I]; T]| {
                native::linear(scale, &weights, &bias, &sequence)
            },
        );

    /// Every entry where it is positive, and zero elsewhere: the rectifier.
    positive_part[S = 4, T = 2, D = 2] = "model_positive_part":
        Function<Matrix<Fixed<S>, T, D>, Matrix<Fixed<S>, T, D>>
        => unary(|sequence: [[Integer; D]; T]| native::positive_part(&sequence));

    /// Two sequences added entry by entry.
    residual[S = 4, T = 2, D = 2] = "model_residual":
        Function2<Matrix<Fixed<S>, T, D>, Matrix<Fixed<S>, T, D>, Matrix<Fixed<S>, T, D>>
        => binary(|left: [[Integer; D]; T], right: [[Integer; D]; T]| {
            native::residual(&left, &right)
        });

    /// `model_unembed weights sequence`: for every position, the token
    /// whose row of the weights has the greatest exact dot product with
    /// the position's row, the first of several.
    unembed[S = 4, V = 3, T = 2, D = 2] = "model_unembed":
        Function2<Matrix<Fixed<S>, V, D>, Matrix<Fixed<S>, T, D>, Vector<Binary, T>>
        => binary(|weights: [[Integer; D]; V], sequence: [[Integer; D]; T]| {
            native::unembed(&weights, &sequence)
        });
}
