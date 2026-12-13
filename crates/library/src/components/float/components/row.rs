//! A row: the dot product of two vectors in the order of a plain loop,
//! from `+0`, every product rounded and then every sum.

use super::scalar::{Add, Multiply, MultiplyWidened};
use crate::evaluation::{Component, Evaluator, Passed};
use crate::number::Floating;
use crate::typed::{Float, FloatFormat, List};

/// `float_vector_dot format w x`: `0 + w₁x₁ + … + wₙxₙ` from the left, a
/// [`Multiply`] and an [`Add`] an entry, as long as the shorter vector.
pub struct Dot<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Dot<P, W> {
    const NAME: &'static str = "float_vector_dot";
    type Arguments = (FloatFormat<P, W>, List<Float<P, W>>, List<Float<P, W>>);
    type Result = Float<P, W>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), w, x): Passed<'_, Self>,
    ) -> Result<Floating<P, W>, E::Error> {
        w.iter().zip(x).try_fold(Floating::ZERO, |sum, (w, x)| {
            let product = evaluator.apply::<Multiply<P, W>>((&(), w, x))?;
            evaluator.apply::<Add<P, W>>((&(), &sum, &product))
        })
    }
}

/// `float_vector_dot_widened narrow format w x`: the dot product of `w`, of
/// the narrower format of `Q` bits, with `x`, a [`MultiplyWidened`] and an
/// [`Add`] an entry.
pub struct DotWidened<const Q: usize, const P: usize, const W: usize>;

impl<const Q: usize, const P: usize, const W: usize> Component for DotWidened<Q, P, W> {
    const NAME: &'static str = "float_vector_dot_widened";
    type Arguments = (FloatFormat<Q, W>, FloatFormat<P, W>, List<Float<Q, W>>, List<Float<P, W>>);
    type Result = Float<P, W>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), (), w, x): Passed<'_, Self>,
    ) -> Result<Floating<P, W>, E::Error> {
        w.iter().zip(x).try_fold(Floating::ZERO, |sum, (w, x)| {
            let product = evaluator.apply::<MultiplyWidened<Q, P, W>>((&(), &(), x, w))?;
            evaluator.apply::<Add<P, W>>((&(), &sum, &product))
        })
    }
}
