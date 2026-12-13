//! The scalar operations: the leaves of the hierarchy, each one operation
//! of the format rounded once, and the two that are a few of them, the
//! rotary pair and the sigmoid-weighted linear unit.

use crate::evaluation::{Component, Evaluator, Passed};
use crate::number::Floating;
use crate::number::float::specification;
use crate::typed::{Float, Float32, FloatFormat, Pair};

/// Binary32.
type Single = Floating<24, 8>;

/// `float_add format x y`: `x + y`.
pub struct Add<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Add<P, W> {
    const NAME: &'static str = "float_add";
    type Arguments = (FloatFormat<P, W>, Float<P, W>, Float<P, W>);
    type Result = Float<P, W>;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        ((), x, y): Passed<'_, Self>,
    ) -> Result<Floating<P, W>, E::Error> {
        Ok(*x + *y)
    }
}

/// `float_subtract format x y`: `x − y`.
pub struct Subtract<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Subtract<P, W> {
    const NAME: &'static str = "float_subtract";
    type Arguments = (FloatFormat<P, W>, Float<P, W>, Float<P, W>);
    type Result = Float<P, W>;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        ((), x, y): Passed<'_, Self>,
    ) -> Result<Floating<P, W>, E::Error> {
        Ok(*x - *y)
    }
}

/// `float_multiply format x y`: `x · y`.
pub struct Multiply<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Multiply<P, W> {
    const NAME: &'static str = "float_multiply";
    type Arguments = (FloatFormat<P, W>, Float<P, W>, Float<P, W>);
    type Result = Float<P, W>;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        ((), x, y): Passed<'_, Self>,
    ) -> Result<Floating<P, W>, E::Error> {
        Ok(*x * *y)
    }
}

/// `float_multiply_widened narrow format x w`: `x · w` for `w` of the
/// narrower format of `Q` bits, widened exactly.
pub struct MultiplyWidened<const Q: usize, const P: usize, const W: usize>;

impl<const Q: usize, const P: usize, const W: usize> Component for MultiplyWidened<Q, P, W> {
    const NAME: &'static str = "float_multiply_widened";
    type Arguments = (FloatFormat<Q, W>, FloatFormat<P, W>, Float<P, W>, Float<Q, W>);
    type Result = Float<P, W>;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        ((), (), x, w): Passed<'_, Self>,
    ) -> Result<Floating<P, W>, E::Error> {
        Ok(*x * specification::convert::<Q, W, P, W>(*w))
    }
}

/// `float_divide format x y`: `x / y`.
pub struct Divide<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Divide<P, W> {
    const NAME: &'static str = "float_divide";
    type Arguments = (FloatFormat<P, W>, Float<P, W>, Float<P, W>);
    type Result = Float<P, W>;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        ((), x, y): Passed<'_, Self>,
    ) -> Result<Floating<P, W>, E::Error> {
        Ok(*x / *y)
    }
}

/// `float_square_root format x`: `√x`.
pub struct SquareRoot<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for SquareRoot<P, W> {
    const NAME: &'static str = "float_square_root";
    type Arguments = (FloatFormat<P, W>, Float<P, W>);
    type Result = Float<P, W>;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        ((), x): Passed<'_, Self>,
    ) -> Result<Floating<P, W>, E::Error> {
        Ok(x.square_root())
    }
}

/// `float32_exp x`: `eˣ` in binary32, by the fixed algorithm of
/// [`exponential`](crate::number::float::exponential).
pub struct Exponential;

impl Component for Exponential {
    const NAME: &'static str = "float32_exp";
    type Arguments = (Float32,);
    type Result = Float32;

    #[inline]
    fn native<E: Evaluator>(_: &mut E, (x,): Passed<'_, Self>) -> Result<Single, E::Error> {
        Ok(x.exp())
    }
}

/// `float_turn format (c, s) a b`: the pair `(a, b)` turned,
/// `(a·c − b·s, a·s + b·c)`, a [`Multiply`] each product, a [`Subtract`]
/// and an [`Add`].
pub struct Turn<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Turn<P, W> {
    const NAME: &'static str = "float_turn";
    type Arguments = (FloatFormat<P, W>, Pair<Float<P, W>, Float<P, W>>, Float<P, W>, Float<P, W>);
    type Result = Pair<Float<P, W>, Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), (cosine, sine), a, b): Passed<'_, Self>,
    ) -> Result<(Floating<P, W>, Floating<P, W>), E::Error> {
        let multiply = |evaluator: &mut E, x: &Floating<P, W>, y: &Floating<P, W>| {
            evaluator.apply::<Multiply<P, W>>((&(), x, y))
        };
        let (a_cosine, b_sine) = (multiply(evaluator, a, cosine)?, multiply(evaluator, b, sine)?);
        let first = evaluator.apply::<Subtract<P, W>>((&(), &a_cosine, &b_sine))?;
        let (a_sine, b_cosine) = (multiply(evaluator, a, sine)?, multiply(evaluator, b, cosine)?);
        let second = evaluator.apply::<Add<P, W>>((&(), &a_sine, &b_cosine))?;
        Ok((first, second))
    }
}

/// `float32_silu g`: `g · (1 / (1 + e^−g))` in binary32, an
/// [`Exponential`], an [`Add`], a [`Divide`] and a [`Multiply`].
pub struct Silu;

impl Component for Silu {
    const NAME: &'static str = "float32_silu";
    type Arguments = (Float32,);
    type Result = Float32;

    fn native<E: Evaluator>(evaluator: &mut E, (g,): Passed<'_, Self>) -> Result<Single, E::Error> {
        let exponential = evaluator.apply::<Exponential>((&-*g,))?;
        let one = Single::ONE;
        let denominator = evaluator.apply::<Add<24, 8>>((&(), &one, &exponential))?;
        let sigmoid = evaluator.apply::<Divide<24, 8>>((&(), &one, &denominator))?;
        evaluator.apply::<Multiply<24, 8>>((&(), g, &sigmoid))
    }
}
