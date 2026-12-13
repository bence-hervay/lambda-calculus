//! The pieces of a Llama layer in floating point: the residual sum, the
//! root-mean-square normalisation, the rotary turn of one pair and of a
//! vector, the softmax, the
//! sigmoid-weighted linear unit and the gated unit, and one head of
//! attention.
//!
//! Each follows the order of operations of
//! [`number::float::network`](crate::number::float::network), its
//! reference, which is that of the float pass of `lambda-emulate`: every
//! operation rounds once, and every sum is a left fold from `+0` in index
//! order, so that the term and the pass agree to the bit. The pieces with
//! an exponential are of binary32, whose exponential
//! [`float32_exp`](super::elementary) is; the others take the format
//! first.
//!
//! The constants of a layer come first, so that a piece applied to them
//! and kept has done what depends on them once: `float_rms_norm format ε
//! gains` and `float_rotate format turns`, whose cosines and sines are
//! prepared once for every head they turn. The rotary table is the cosine
//! and the sine of every pair's angle at the position, which depend on
//! the position and the model alone: the pass computes them by the host's
//! power, cosine and sine, constants of the model.
//!
//! # Cost
//!
//! Each piece costs the operations its order names, and the
//! [laws](crate::cost::law) of the group bound them per entry: a
//! normalisation four operations an entry and a division, a root and a
//! division more; a turn four products and two sums a pair; a softmax an
//! exponential, a difference, a sum and a quotient an entry; a gated unit
//! an exponential, a sum, a quotient and two products an entry; a head of
//! attention, per position, two dot products of its width, a quotient and
//! the softmax's entry. The exponential is most of every piece that has
//! one.

mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::number::Floating;
use crate::number::float::network;
use crate::reference::native::{binary, curried, ternary, unary};
use crate::typed::{
    Float, FloatFormat, Function, Function2, Function3, Function4, Matrix, Pair, Vector,
};

/// Binary32.
type Single = Floating<24, 8>;

/// Binary32 as a type of terms.
type Float32 = Float<24, 8>;

/// The entries of a vector of `N`, from a reference that gives as many.
fn entries<T, const N: usize>(entries: Vec<T>) -> [T; N] {
    entries.try_into().unwrap_or_else(|_| unreachable!("a reference gives an entry for each"))
}

component_group! {
    /// The pieces of a Llama layer.
    pub struct FloatNetwork {
        family: "float",
        group: "network",
        names: Naming::Prefixed(&["float"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `x_j + a_j`, entry by entry: a residual sum.
    vector_add[P = 24, W = 8, N = 3] = "float_vector_add":
        Function3<FloatFormat<P, W>, Vector<Float<P, W>, N>, Vector<Float<P, W>, N>, Vector<Float<P, W>, N>>
        => ternary(|(): (), left: [Floating<P, W>; N], right: [Floating<P, W>; N]| {
            entries::<_, N>(network::vector_add(&left, &right))
        });

    /// `float_rms_norm format ε g x`: `g_j · (r · x_j)` for `r` one over
    /// the root of the mean of the squares of `x` plus `ε`.
    rms_norm[P = 24, W = 8, N = 3] = "float_rms_norm":
        Function4<
            FloatFormat<P, W>,
            Float<P, W>,
            Vector<Float<P, W>, N>,
            Vector<Float<P, W>, N>,
            Vector<Float<P, W>, N>,
        >
        => curried(
            |(): (), epsilon: Floating<P, W>, gains: [Floating<P, W>; N], input: [Floating<P, W>; N]| {
                entries::<_, N>(network::rms_norm(epsilon, &gains, &input))
            },
        );

    /// `float_turn format (c, s) a b`: the pair `(a, b)` turned,
    /// `(a·c − b·s, a·s + b·c)`.
    turn[P = 24, W = 8] = "float_turn":
        Function4<
            FloatFormat<P, W>,
            Pair<Float<P, W>, Float<P, W>>,
            Float<P, W>,
            Float<P, W>,
            Pair<Float<P, W>, Float<P, W>>,
        >
        => curried(
            |(): (), turn: (Floating<P, W>, Floating<P, W>), a: Floating<P, W>, b: Floating<P, W>| {
                network::turn(turn, a, b)
            },
        );

    /// `float_rotate format turns v`: every pair `(a, b)` of `v` turned by
    /// its `(cos, sin)` of the table, which starts again when it runs out:
    /// `(a·cos − b·sin, a·sin + b·cos)`.
    rotate[P = 24, W = 8, T = 2, N = 4] = "float_rotate":
        Function3<
            FloatFormat<P, W>,
            Vector<Pair<Float<P, W>, Float<P, W>>, T>,
            Vector<Float<P, W>, N>,
            Vector<Float<P, W>, N>,
        >
        => ternary(
            |(): (), turns: [(Floating<P, W>, Floating<P, W>); T], vector: [Floating<P, W>; N]| {
                entries::<_, N>(network::rotate(&turns, &vector))
            },
        );

    /// The softmax of binary32: `e^(z_u − M)` over the sum of them all,
    /// `M` the first greatest entry.
    softmax[N = 3] = "float32_softmax": Function<Vector<Float32, N>, Vector<Float32, N>>
        => unary(|scores: [Single; N]| entries::<_, N>(network::softmax(&scores)));

    /// `g · (1 / (1 + e^−g))` in binary32: the sigmoid-weighted linear unit.
    silu = "float32_silu": Function<Float32, Float32> => unary(network::silu);

    /// `silu(g_i) · u_i`, entry by entry, in binary32: the gated unit.
    gated_unit[N = 3] = "float32_gated_unit":
        Function2<Vector<Float32, N>, Vector<Float32, N>, Vector<Float32, N>>
        => binary(|gate: [Single; N], up: [Single; N]| {
            entries::<_, N>(network::gated_unit(&gate, &up))
        });

    /// `float32_attention_head scale q keys values`: what one head of
    /// attention receives from the positions so far, in binary32.
    attention_head[S = 2, H = 3] = "float32_attention_head":
        Function4<Float32, Vector<Float32, H>, Matrix<Float32, S, H>, Matrix<Float32, S, H>, Vector<Float32, H>>
        => curried(|scale: Single, query: [Single; H], keys: [[Single; H]; S], values: [[Single; H]; S]| {
            entries::<_, H>(network::attention_head(scale, &query, &keys, &values))
        });
}
