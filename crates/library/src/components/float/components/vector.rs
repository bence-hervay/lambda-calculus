//! The operations on whole vectors: the products of a matrix with a
//! vector, the residual sum, the normalisation, the rotation, the softmax,
//! the gated units, the largest magnitude, the quantisation, the
//! dequantisation, and the choice of a token, the greatest or drawn.

use std::cmp::Ordering;

use super::row::{Dot, DotWidened};
use super::scalar::{
    Add, Divide, Exponential, FromInteger, Maximum, Multiply, Silu, SquareRoot, SquaredRectifier,
    Subtract, ToIntegerSaturated, Turn, named,
};
use crate::TokenId;
use crate::components::control::sample::SamplingTable;
use crate::evaluation::{Built, Component, Constant, Evaluator, Passed, SharedValue, TermCell};
use crate::number::float::{network, specification};
use crate::number::{FixedExponential, Floating, Integer, Natural};
use crate::typed::{Binary, Church, Float, Float32, FloatFormat, List, Pair, Signed, Token, Trie};

/// Binary32.
type Single = Floating<24, 8>;

/// `float_matrix_apply format m x`: every row's [`Dot`] product with `x`.
/// Every row is passed as the row of the held matrix, and `x` with one
/// cell for all of them, so that no term is built twice in a store.
pub struct Apply<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Apply<P, W> {
    const NAME: &'static str = "float_matrix_apply";
    type Arguments = (FloatFormat<P, W>, Constant<List<List<Float<P, W>>>>, List<Float<P, W>>);
    type Result = List<Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), matrix, x): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        let cell = TermCell::new();
        let x = SharedValue::new(x, &cell);
        (0..matrix.value().len())
            .map(|row| {
                let row = matrix.row(row);
                evaluator.apply::<Dot<P, W>>((&(), row.shared(), x))
            })
            .collect()
    }
}

/// `float_matrix_apply_widened narrow format m x`: every row's
/// [`DotWidened`] product with `x`, the rows of the narrower format of `Q`
/// bits, each passed as the row of the held matrix and `x` with one cell
/// for all of them.
pub struct ApplyWidened<const Q: usize, const P: usize, const W: usize>;

impl<const Q: usize, const P: usize, const W: usize> Component for ApplyWidened<Q, P, W> {
    const NAME: &'static str = "float_matrix_apply_widened";
    type Arguments = (
        FloatFormat<Q, W>,
        FloatFormat<P, W>,
        Constant<List<List<Float<Q, W>>>>,
        List<Float<P, W>>,
    );
    type Result = List<Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), (), matrix, x): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        let cell = TermCell::new();
        let x = SharedValue::new(x, &cell);
        (0..matrix.value().len())
            .map(|row| {
                let row = matrix.row(row);
                evaluator.apply::<DotWidened<Q, P, W>>((&(), &(), row.shared(), x))
            })
            .collect()
    }
}

/// `float_vector_add format x a`: the two [`Add`]ed entry by entry, as
/// far as the shorter goes: a residual sum.
pub struct Residual<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Residual<P, W> {
    const NAME: &'static str = "float_vector_add";
    type Arguments = (FloatFormat<P, W>, List<Float<P, W>>, List<Float<P, W>>);
    type Result = List<Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), x, added): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        x.iter().zip(added).map(|(x, a)| evaluator.apply::<Add<P, W>>((&(), x, a))).collect()
    }
}

/// `float_rms_norm format ε gains x`: the sum of the squares, the [`Dot`]
/// product of `x` with itself; over the length, a [`Divide`]; plus `ε`, an
/// [`Add`]; `r` one over its [`SquareRoot`], a [`Divide`]; and every entry
/// `gain · (r · x)`, two [`Multiply`]s.
pub struct Normalise<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Normalise<P, W> {
    const NAME: &'static str = "float_rms_norm";
    type Arguments =
        (FloatFormat<P, W>, Float<P, W>, Constant<List<Float<P, W>>>, List<Float<P, W>>);
    type Result = List<Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), epsilon, gains, x): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        let cell = TermCell::new();
        let shared = SharedValue::new(x, &cell);
        let squares = evaluator.apply::<Dot<P, W>>((&(), shared, shared))?;
        let length = u64::try_from(x.len()).unwrap_or(u64::MAX);
        let count: Floating<P, W> = specification::round(false, &Natural::from(length), 0);
        let mean = evaluator.apply::<Divide<P, W>>((&(), &squares, &count))?;
        let mean = evaluator.apply::<Add<P, W>>((&(), &mean, epsilon))?;
        let root = evaluator.apply::<SquareRoot<P, W>>((&(), &mean))?;
        let reciprocal = evaluator.apply::<Divide<P, W>>((&(), &Floating::ONE, &root))?;
        gains
            .value()
            .iter()
            .zip(x)
            .map(|(gain, x)| {
                let scaled = evaluator.apply::<Multiply<P, W>>((&(), &reciprocal, x))?;
                evaluator.apply::<Multiply<P, W>>((&(), gain, &scaled))
            })
            .collect()
    }
}

/// `float_rotate format turns x`: every pair of `x` given a [`Turn`] by the
/// next turn of the table, the table begun again when it runs out; a last
/// entry of no pair, and a vector turned by an empty table, stay. Every
/// turn is passed with one cell for the pairs of all the heads it turns.
pub struct Rotate<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Rotate<P, W> {
    const NAME: &'static str = "float_rotate";
    type Arguments =
        (FloatFormat<P, W>, Constant<List<Pair<Float<P, W>, Float<P, W>>>>, List<Float<P, W>>);
    type Result = List<Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), turns, x): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        let turns = turns.value();
        if turns.is_empty() {
            return Ok(x.clone());
        }
        let cells: Vec<TermCell> = turns.iter().map(|_| TermCell::new()).collect();
        let shared: Vec<SharedValue<'_, _>> =
            turns.iter().zip(&cells).map(|(turn, cell)| SharedValue::new(turn, cell)).collect();
        let mut turned = Vec::with_capacity(x.len());
        let pairs = x.chunks_exact(2);
        let rest = pairs.remainder();
        for (&turn, pair) in shared.iter().cycle().zip(pairs) {
            let (a, b) = evaluator.apply::<Turn<P, W>>((&(), turn, &pair[0], &pair[1]))?;
            turned.extend([a, b]);
        }
        turned.extend_from_slice(rest);
        Ok(turned)
    }
}

/// `float32_softmax z`, `float64_softmax z` or `float8_softmax z`: `M`
/// the first greatest
/// entry; every entry less `M`, a [`Subtract`], through the
/// [`Exponential`]; their sum from `+0`, an [`Add`] each; and every
/// exponential over the sum, a [`Divide`].
pub struct Softmax<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Softmax<P, W>
where
    Floating<P, W>: FixedExponential,
{
    const NAME: &'static str =
        named::<P, W>("float32_softmax", "float64_softmax", "float8_softmax");
    type Arguments = (List<Float<P, W>>,);
    type Result = List<Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (scores,): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        let Some(&first) = scores.first() else { return Ok(Vec::new()) };
        let greatest = scores.iter().fold(first, |greatest, &z| {
            if z.compare(greatest) == Some(Ordering::Greater) { z } else { greatest }
        });
        let exponentials = scores
            .iter()
            .map(|z| {
                let below = evaluator.apply::<Subtract<P, W>>((&(), z, &greatest))?;
                evaluator.apply::<Exponential<P, W>>((&below,))
            })
            .collect::<Result<Vec<Floating<P, W>>, E::Error>>()?;
        let sum = exponentials.iter().try_fold(Floating::ZERO, |sum, exponential| {
            evaluator.apply::<Add<P, W>>((&(), &sum, exponential))
        })?;
        exponentials
            .iter()
            .map(|exponential| evaluator.apply::<Divide<P, W>>((&(), exponential, &sum)))
            .collect()
    }
}

/// `float32_gated_unit gate up`: `silu(g) · u` entry by entry, a [`Silu`]
/// and a [`Multiply`] each, as far as the shorter goes.
pub struct Gated;

impl Component for Gated {
    const NAME: &'static str = "float32_gated_unit";
    type Arguments = (List<Float32>, List<Float32>);
    type Result = List<Float32>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (gate, up): Passed<'_, Self>,
    ) -> Result<Vec<Single>, E::Error> {
        gate.iter()
            .zip(up)
            .map(|(g, u)| {
                let silu = evaluator.apply::<Silu>((g,))?;
                evaluator.apply::<Multiply<24, 8>>((&(), &silu, u))
            })
            .collect()
    }
}

/// `float_squared_gated_unit format gate up`: `sq(g) · u` entry by entry,
/// a [`SquaredRectifier`] and a [`Multiply`] each, as far as the shorter
/// goes.
pub struct SquaredGated<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for SquaredGated<P, W> {
    const NAME: &'static str = "float_squared_gated_unit";
    type Arguments = (FloatFormat<P, W>, List<Float<P, W>>, List<Float<P, W>>);
    type Result = List<Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), gate, up): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        gate.iter()
            .zip(up)
            .map(|(g, u)| {
                let square = evaluator.apply::<SquaredRectifier<P, W>>((&(), g))?;
                evaluator.apply::<Multiply<P, W>>((&(), &square, u))
            })
            .collect()
    }
}

/// `float_vector_largest_magnitude x`: the [`Maximum`] of every entry's
/// magnitude and the largest before it, from `+0`.
pub struct LargestMagnitude<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for LargestMagnitude<P, W> {
    const NAME: &'static str = "float_vector_largest_magnitude";
    type Arguments = (List<Float<P, W>>,);
    type Result = Float<P, W>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (x,): Passed<'_, Self>,
    ) -> Result<Floating<P, W>, E::Error> {
        x.iter().try_fold(Floating::ZERO, |largest, entry| {
            evaluator.apply::<Maximum<P, W>>((&largest, &entry.absolute()))
        })
    }
}

/// `float_vector_argmax logits`: the token of the first greatest logit,
/// the NaN above every number, so the first NaN if there is one; the
/// token zero for no logits.
pub struct Choose<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Choose<P, W> {
    const NAME: &'static str = "float_vector_argmax";
    type Arguments = (List<Float<P, W>>,);
    type Result = Token;

    fn native<E: Evaluator>(_: &mut E, (logits,): Passed<'_, Self>) -> Result<TokenId, E::Error> {
        Ok(TokenId::from_index(network::argmax(logits)).expect("a token's number within a u32"))
    }
}

/// `float_sample_logits format f table logits state`: the token drawn from
/// `logits`, each read as the nearest integer with `f` bits after the point,
/// by the weights of `table`, and the state of the generator after, as
/// [`SamplingTable::draw`] draws them: the integer models' sampled choice,
/// its table passed as theirs is, built once.
pub struct Sample<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Sample<P, W> {
    const NAME: &'static str = "float_sample_logits";
    type Arguments = (
        FloatFormat<P, W>,
        Church,
        Built<SamplingTable, Pair<Binary, Trie<Binary>>>,
        List<Float<P, W>>,
        Binary,
    );
    type Result = Pair<Binary, Binary>;

    fn native<E: Evaluator>(
        _: &mut E,
        ((), fraction, table, logits, state): Passed<'_, Self>,
    ) -> Result<(Natural, Natural), E::Error> {
        let drawn = table.value().draw(&network::fixed_logits(*fraction, logits), state.clone());
        Ok((drawn.index, drawn.state))
    }
}

/// `float_quantize format b f x`: the [`LargestMagnitude`] of `x`, its
/// [`Maximum`] with the floor `f`, and the scale `(2^(b−1) − 1)` over it, a
/// [`Divide`]; and every entry times the scale, a [`Multiply`], held to the
/// nearest integer of `b` bits, a [`ToIntegerSaturated`]. The result is the
/// scale and the integers.
pub struct Quantize<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Quantize<P, W> {
    const NAME: &'static str = "float_quantize";
    type Arguments = (FloatFormat<P, W>, Church, Float<P, W>, List<Float<P, W>>);
    type Result = Pair<Float<P, W>, List<Signed>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), width, floor, x): Passed<'_, Self>,
    ) -> Result<(Floating<P, W>, Vec<Integer>), E::Error> {
        let largest = evaluator.apply::<LargestMagnitude<P, W>>((x,))?;
        let held = evaluator.apply::<Maximum<P, W>>((floor, &largest))?;
        let most = network::largest_of_width::<P, W>(*width);
        let scale = evaluator.apply::<Divide<P, W>>((&(), &most, &held))?;
        let integers = x
            .iter()
            .map(|entry| {
                let product = evaluator.apply::<Multiply<P, W>>((&(), &scale, entry))?;
                evaluator.apply::<ToIntegerSaturated<P, W>>((&(), width, &product))
            })
            .collect::<Result<Vec<Integer>, E::Error>>()?;
        Ok((scale, integers))
    }
}

/// `float_dequantize format w s S`: the weights' scale `w` over the
/// activations' scale `s`, a [`Divide`], once; and every sum, a
/// [`FromInteger`], times that quotient, a [`Multiply`].
pub struct Dequantize<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Dequantize<P, W> {
    const NAME: &'static str = "float_dequantize";
    type Arguments = (FloatFormat<P, W>, Float<P, W>, Float<P, W>, List<Signed>);
    type Result = List<Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), weight, scale, sums): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        let factor = evaluator.apply::<Divide<P, W>>((&(), weight, scale))?;
        sums.iter()
            .map(|sum| {
                let number = evaluator.apply::<FromInteger<P, W>>((&(), sum))?;
                evaluator.apply::<Multiply<P, W>>((&(), &factor, &number))
            })
            .collect()
    }
}
