//! The pieces of a Llama layer in floating point: the residual sum, the
//! root-mean-square normalisation, the rotary turn of one pair and of a
//! vector, the softmax, the
//! sigmoid-weighted linear unit and the gated unit, and one head of
//! attention; and those `BitNet` b1.58's layer adds: the squared
//! rectifier and its gated unit, the largest magnitude of a vector, the
//! quantisation of a vector to integers of a stated width by it, and the
//! dequantisation of the integer sums a product of ternary weights makes;
//! and the choice of the next token from a model's logits, the first
//! greatest.
//!
//! Each follows the order of operations of
//! [`number::float::network`](crate::number::float::network), its
//! reference, which is that of the float pass of `lambda-emulate`: every
//! operation rounds once, and every sum is a left fold from `+0` in index
//! order, so that the term and the pass agree to the bit. The softmax and
//! the head of attention are of binary32, of binary64 and of float8, each
//! by its own [exponential](super::elementary), `float32_exp`,
//! `float64_exp` or `float8_exp`; the unit and the gated unit are of
//! binary32; the others take the format first.
//!
//! The softmax and the head of float8 are written for normal order, to be
//! watched as they reduce a step at a time: normal order computes an
//! argument once for every use of it, so they hand every value they read
//! more than once (the scores, the greatest, the exponentials, their sum
//! and the weights) on in normal form first. They do the same operations
//! in the same order as the others, and have the same reference; reduced
//! in normal order, the softmax of two entries takes some thousands of
//! beta-steps and the head over two positions of two some tens of
//! thousands.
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
//! one. The squared gated unit is two products an entry; the largest
//! magnitude a comparison an entry; and a quantisation that comparison, a
//! product by the scale, prepared once for the vector, and a conversion
//! to an integer an entry, the product most of it; a dequantisation a
//! conversion from an integer and a product an entry, the product most of
//! it, and one quotient a vector.
//!
//! # Quantisation
//!
//! `float_quantize format b f x` is the quantisation of `BitNet` b1.58's
//! activations: the scale `s = (2^(b−1) − 1) / max(f, max_j |x_j|)`, with
//! the floor `f` keeping it from a vector of zeros, and every entry the
//! nearest integer to `x_j · s`, a tie to the even one, held to `b` bits
//! (`float_to_integer_saturated`); the result is the pair of `s` and the
//! integers, which a product of ternary weights sums exactly and
//! `float_from_integer` brings back. A NaN among the entries makes the
//! scale the NaN and every integer zero, and an infinity makes the scale
//! zero.
//!
//! `float_dequantize format w s S` brings the integer sums `S_j` of the
//! ternary product back: `y_j = S_j · (w / s)`, with `w` the weights'
//! scale and `s` the activations', their quotient rounded once a vector
//! and every sum first the nearest number of the format. A sum is exact
//! in the format as long as it is below `2^p`: for activations of eight
//! bits, a row of up to `2^(p−7)` weights.

mod laws;
#[cfg(test)]
mod probes;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::components::control::sample::draw_weighted;
use crate::number::float::network;
use crate::number::{Floating, Integer, Natural};
use crate::reference::ReferenceOverflow;
use crate::reference::native::{binary, curried, ternary, unary};
use crate::typed::{
    Binary, Church, Float, FloatFormat, Function, Function2, Function3, Function4, Function5,
    Matrix, NativeFunction, Pair, Signed, Trie, Vector,
};

/// Binary32.
type Single = Floating<24, 8>;

/// Binary32 as a type of terms.
type Float32 = Float<24, 8>;

/// Binary64.
type Double = Floating<53, 11>;

/// Binary64 as a type of terms.
type Float64 = Float<53, 11>;

/// The 8-bit format.
type Small = Floating<4, 4>;

/// The 8-bit format as a type of terms.
type Float8 = Float<4, 4>;

/// The entries of a vector of `N`, from a reference that gives as many.
fn entries<T, const N: usize>(entries: Vec<T>) -> [T; N] {
    entries.try_into().unwrap_or_else(|_| unreachable!("a reference gives an entry for each"))
}

component_group! {
    /// The pieces of a Llama layer and of `BitNet` b1.58's.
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

    /// The softmax of binary64, by its exponential `float64_exp`: of one
    /// entry here, so that the group checks within the library's fuel.
    softmax_binary64[N = 1] = "float64_softmax": Function<Vector<Float64, N>, Vector<Float64, N>>
        => unary(|scores: [Double; N]| entries::<_, N>(network::softmax(&scores)));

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

    /// `float64_attention_head scale q keys values`: the same in binary64,
    /// over one position here, so that the group checks within the
    /// library's fuel.
    attention_head_binary64[S = 1, H = 2] = "float64_attention_head":
        Function4<Float64, Vector<Float64, H>, Matrix<Float64, S, H>, Matrix<Float64, S, H>, Vector<Float64, H>>
        => curried(|scale: Double, query: [Double; H], keys: [[Double; H]; S], values: [[Double; H]; S]| {
            entries::<_, H>(network::attention_head(scale, &query, &keys, &values))
        });

    /// The softmax of float8, by its correctly rounded exponential
    /// `float8_exp`, every value read twice in normal form first.
    softmax_float8[N = 2] = "float8_softmax": Function<Vector<Float8, N>, Vector<Float8, N>>
        => unary(|scores: [Small; N]| entries::<_, N>(network::softmax(&scores)));

    /// `float8_attention_head scale q keys values`: the same in float8,
    /// every value read twice in normal form first.
    attention_head_float8[S = 2, H = 2] = "float8_attention_head":
        Function4<Float8, Vector<Float8, H>, Matrix<Float8, S, H>, Matrix<Float8, S, H>, Vector<Float8, H>>
        => curried(|scale: Small, query: [Small; H], keys: [[Small; H]; S], values: [[Small; H]; S]| {
            entries::<_, H>(network::attention_head(scale, &query, &keys, &values))
        });

    /// `max(x, 0)²`, rounded once as a product is: `+0` at and below zero,
    /// and the NaN for the NaN.
    squared_rectifier[P = 24, W = 8] = "float_squared_rectifier":
        Function2<FloatFormat<P, W>, Float<P, W>, Float<P, W>>
        => binary(|(): (), x: Floating<P, W>| network::squared_rectifier(x));

    /// `sq(g_i) · u_i`, entry by entry: the gated unit of the squared
    /// rectifier, as `BitNet` b1.58 has it.
    squared_gated_unit[P = 24, W = 8, N = 3] = "float_squared_gated_unit":
        Function3<FloatFormat<P, W>, Vector<Float<P, W>, N>, Vector<Float<P, W>, N>, Vector<Float<P, W>, N>>
        => ternary(|(): (), gate: [Floating<P, W>; N], up: [Floating<P, W>; N]| {
            entries::<_, N>(network::squared_gated_unit(&gate, &up))
        });

    /// The largest magnitude of the entries, from `+0`; the NaN if any
    /// entry is the NaN.
    vector_largest_magnitude[P = 24, W = 8, N = 3] = "float_vector_largest_magnitude":
        Function<Vector<Float<P, W>, N>, Float<P, W>>
        => unary(|vector: [Floating<P, W>; N]| network::largest_magnitude(&vector));

    /// The position of the greatest entry, counted from zero: the first of
    /// several equal ones, and the first NaN if there is one; zero for no
    /// entries. It needs no format.
    vector_argmax[P = 24, W = 8, N = 3] = "float_vector_argmax":
        Function<Vector<Float<P, W>, N>, Binary>
        => unary(|vector: [Floating<P, W>; N]| Natural::from(network::argmax(&vector) as u64));

    /// `float_sample_logits format f table logits state`: a token drawn from
    /// the logits by `sample_logits`, every logit read as the nearest integer
    /// with `f` bits after the point, held to 64 bits; and the state of the
    /// generator after.
    sample_logits[P = 24, W = 8, N = 3] = "float_sample_logits":
        Function5<
            FloatFormat<P, W>,
            Church,
            Pair<Binary, Trie<Binary>>,
            Vector<Float<P, W>, N>,
            Binary,
            Pair<Binary, Binary>,
        >
        => curried(|(): (),
                    fraction: u64,
                    (length, trie): (Natural, NativeFunction<Binary, Binary>),
                    logits: [Floating<P, W>; N],
                    state: Natural|
            -> Result<(Natural, Natural), ReferenceOverflow> {
            // The weights as sample_logits gives them: a logit's distance
            // below the greatest, looked up within the table's length.
            let integers = network::fixed_logits(fraction, &logits);
            let greatest = integers.iter().max().cloned().unwrap_or_else(Integer::zero);
            let weights = integers
                .iter()
                .map(|integer| {
                    let distance = Natural::try_from(&(&greatest - integer))
                        .unwrap_or_else(|_| unreachable!("no logit is above the greatest"));
                    if distance < length { trie(distance) } else { Ok(Natural::zero()) }
                })
                .collect::<Result<Vec<Natural>, ReferenceOverflow>>()?;
            let drawn = draw_weighted(&weights, state);
            Ok((drawn.index, drawn.state))
        });

    /// `float_quantize format b f x`: the scale `s = (2^(b−1) − 1) /
    /// max(f, largest magnitude of x)` and every entry the nearest integer
    /// to `x_j · s` held to `b` bits, as `BitNet` b1.58 quantises the
    /// activations of a linear map.
    quantize[P = 24, W = 8, N = 3] = "float_quantize":
        Function4<
            FloatFormat<P, W>,
            Church,
            Float<P, W>,
            Vector<Float<P, W>, N>,
            Pair<Float<P, W>, Vector<Signed, N>>,
        >
        => curried(|(): (), width: u64, floor: Floating<P, W>, vector: [Floating<P, W>; N]| {
            let (scale, integers) = network::quantize(width, floor, &vector);
            (scale, entries::<_, N>(integers))
        });

    /// `float_dequantize format w s S`: every integer sum `S_j` of a ternary
    /// product as the nearest number of the format, times `w / s`, the
    /// weights' scale over the activations', rounded once for the vector.
    dequantize[P = 24, W = 8, N = 3] = "float_dequantize":
        Function4<
            FloatFormat<P, W>,
            Float<P, W>,
            Float<P, W>,
            Vector<Signed, N>,
            Vector<Float<P, W>, N>,
        >
        => curried(|(): (), weight: Floating<P, W>, scale: Floating<P, W>, sums: [Integer; N]| {
            entries::<_, N>(network::dequantize(weight, scale, &sums))
        });
}
