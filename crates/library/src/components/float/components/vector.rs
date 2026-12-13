//! The operations on whole vectors: the products of a matrix with a
//! vector, the residual sum, the normalisation, the rotation, the softmax
//! and the gated unit.

use std::cmp::Ordering;

use super::row::{Dot, DotWidened};
use super::scalar::{Add, Divide, Exponential, Multiply, Silu, SquareRoot, Subtract, Turn};
use crate::evaluation::{Component, Constant, Evaluator, Passed};
use crate::number::float::specification;
use crate::number::{Floating, Natural};
use crate::typed::{Float, Float32, FloatFormat, List, Pair};

/// Binary32.
type Single = Floating<24, 8>;

/// `float_matrix_apply format m x`: every row's [`Dot`] product with `x`.
pub struct Apply<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Apply<P, W> {
    const NAME: &'static str = "float_matrix_apply";
    type Arguments = (FloatFormat<P, W>, Constant<List<List<Float<P, W>>>>, List<Float<P, W>>);
    type Result = List<Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), matrix, x): Passed<'_, Self>,
    ) -> Result<Vec<Floating<P, W>>, E::Error> {
        matrix.value().iter().map(|row| evaluator.apply::<Dot<P, W>>((&(), row, x))).collect()
    }
}

/// `float_matrix_apply_widened narrow format m x`: every row's
/// [`DotWidened`] product with `x`, the rows of the narrower format of `Q`
/// bits.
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
        matrix
            .value()
            .iter()
            .map(|row| evaluator.apply::<DotWidened<Q, P, W>>((&(), &(), row, x)))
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
        let squares = evaluator.apply::<Dot<P, W>>((&(), x, x))?;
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
/// entry of no pair, and a vector turned by an empty table, stay.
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
        let mut turned = Vec::with_capacity(x.len());
        let pairs = x.chunks_exact(2);
        let rest = pairs.remainder();
        for (turn, pair) in turns.iter().cycle().zip(pairs) {
            let (a, b) = evaluator.apply::<Turn<P, W>>((&(), turn, &pair[0], &pair[1]))?;
            turned.extend([a, b]);
        }
        turned.extend_from_slice(rest);
        Ok(turned)
    }
}

/// `float32_softmax z`: `M` the first greatest entry; every entry less `M`,
/// a [`Subtract`], through the [`Exponential`]; their sum from `+0`, an
/// [`Add`] each; and every exponential over the sum, a [`Divide`].
pub struct Softmax;

impl Component for Softmax {
    const NAME: &'static str = "float32_softmax";
    type Arguments = (List<Float32>,);
    type Result = List<Float32>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        (scores,): Passed<'_, Self>,
    ) -> Result<Vec<Single>, E::Error> {
        let Some(&first) = scores.first() else { return Ok(Vec::new()) };
        let greatest = scores.iter().fold(first, |greatest, &z| {
            if z.compare(greatest) == Some(Ordering::Greater) { z } else { greatest }
        });
        let exponentials = scores
            .iter()
            .map(|z| {
                let below = evaluator.apply::<Subtract<24, 8>>((&(), z, &greatest))?;
                evaluator.apply::<Exponential>((&below,))
            })
            .collect::<Result<Vec<Single>, E::Error>>()?;
        let sum = exponentials.iter().try_fold(Single::ZERO, |sum, exponential| {
            evaluator.apply::<Add<24, 8>>((&(), &sum, exponential))
        })?;
        exponentials
            .iter()
            .map(|exponential| evaluator.apply::<Divide<24, 8>>((&(), exponential, &sum)))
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
