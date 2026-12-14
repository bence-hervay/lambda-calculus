//! The scalar operations: the leaves of the hierarchy, each one operation
//! of the format rounded once or one conversion, and the three that are a
//! few of them, the rotary pair, the sigmoid-weighted linear unit and the
//! squared rectifier.

use crate::evaluation::{Component, Evaluator, Passed, Shared};
use crate::number::float::specification;
use crate::number::{FixedExponential, FloatParts, Floating, Integer};
use crate::typed::{Church, Float, Float32, FloatFormat, Pair, Signed};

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

/// The name of a term of binary32, of binary64 or of float8, the formats
/// with a [`FixedExponential`]: the bound on a component keeps out every
/// other.
pub(super) const fn named<const P: usize, const W: usize>(
    binary32: &'static str,
    binary64: &'static str,
    float8: &'static str,
) -> &'static str {
    match (P, W) {
        (24, 8) => binary32,
        (53, 11) => binary64,
        (4, 4) => float8,
        _ => panic!("only binary32, binary64 and float8 have a fixed exponential"),
    }
}

/// `float32_exp x`, `float64_exp x` or `float8_exp x`: `eˣ` by the
/// fixed algorithm of the format,
/// [`exponential`](crate::number::float::exponential),
/// [`binary64`](crate::number::float::exponential::binary64) or the
/// table of [`float8`](crate::number::float::exponential::float8).
pub struct Exponential<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Exponential<P, W>
where
    Floating<P, W>: FixedExponential,
{
    const NAME: &'static str = named::<P, W>("float32_exp", "float64_exp", "float8_exp");
    type Arguments = (Float<P, W>,);
    type Result = Float<P, W>;

    #[inline]
    fn native<E: Evaluator>(_: &mut E, (x,): Passed<'_, Self>) -> Result<Floating<P, W>, E::Error> {
        Ok(x.exponential())
    }
}

/// `float_turn format (c, s) a b`: the pair `(a, b)` turned,
/// `(a·c − b·s, a·s + b·c)`, a [`Multiply`] each product, a [`Subtract`]
/// and an [`Add`]. The turn is [`Shared`]: a rotation gives one turn to the
/// pair of every head at its place.
pub struct Turn<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Turn<P, W> {
    const NAME: &'static str = "float_turn";
    type Arguments =
        (FloatFormat<P, W>, Shared<Pair<Float<P, W>, Float<P, W>>>, Float<P, W>, Float<P, W>);
    type Result = Pair<Float<P, W>, Float<P, W>>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), turn, a, b): Passed<'_, Self>,
    ) -> Result<(Floating<P, W>, Floating<P, W>), E::Error> {
        let (cosine, sine) = turn.value();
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
        let exponential = evaluator.apply::<Exponential<24, 8>>((&-*g,))?;
        let one = Single::ONE;
        let denominator = evaluator.apply::<Add<24, 8>>((&(), &one, &exponential))?;
        let sigmoid = evaluator.apply::<Divide<24, 8>>((&(), &one, &denominator))?;
        evaluator.apply::<Multiply<24, 8>>((&(), g, &sigmoid))
    }
}

/// `float_maximum x y`: the larger, the NaN if either is, `+0` above `−0`.
pub struct Maximum<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for Maximum<P, W> {
    const NAME: &'static str = "float_maximum";
    type Arguments = (Float<P, W>, Float<P, W>);
    type Result = Float<P, W>;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        (x, y): Passed<'_, Self>,
    ) -> Result<Floating<P, W>, E::Error> {
        Ok(x.maximum(*y))
    }
}

/// `float_from_integer format i`: the integer `i` as a number of the
/// format, rounded.
pub struct FromInteger<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for FromInteger<P, W> {
    const NAME: &'static str = "float_from_integer";
    type Arguments = (FloatFormat<P, W>, Signed);
    type Result = Float<P, W>;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        ((), integer): Passed<'_, Self>,
    ) -> Result<Floating<P, W>, E::Error> {
        Ok(Floating::from_integer(integer))
    }
}

/// `float_to_integer_saturated format b x`: the integer nearest `x`, a tie
/// to the even one, held to `b` bits.
pub struct ToIntegerSaturated<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for ToIntegerSaturated<P, W> {
    const NAME: &'static str = "float_to_integer_saturated";
    type Arguments = (FloatFormat<P, W>, Church, Float<P, W>);
    type Result = Signed;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        ((), width, x): Passed<'_, Self>,
    ) -> Result<Integer, E::Error> {
        Ok(x.to_integer_saturated(*width))
    }
}

/// `float_widen narrow format x`: `x` of the narrow format of `Q` and `V`
/// as a number of the format that holds it, exactly.
pub struct Widen<const Q: usize, const V: usize, const P: usize, const W: usize>;

impl<const Q: usize, const V: usize, const P: usize, const W: usize> Component
    for Widen<Q, V, P, W>
{
    const NAME: &'static str = "float_widen";
    type Arguments = (FloatFormat<Q, V>, FloatFormat<P, W>, Float<Q, V>);
    type Result = Float<P, W>;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        ((), (), x): Passed<'_, Self>,
    ) -> Result<Floating<P, W>, E::Error> {
        Ok(x.convert())
    }
}

/// `float_convert source target x`: `x` as a number of the target format
/// of `Q` and `V`, rounded.
pub struct Convert<const P: usize, const W: usize, const Q: usize, const V: usize>;

impl<const P: usize, const W: usize, const Q: usize, const V: usize> Component
    for Convert<P, W, Q, V>
{
    const NAME: &'static str = "float_convert";
    type Arguments = (FloatFormat<P, W>, FloatFormat<Q, V>, Float<P, W>);
    type Result = Float<Q, V>;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        ((), (), x): Passed<'_, Self>,
    ) -> Result<Floating<Q, V>, E::Error> {
        Ok(x.convert())
    }
}

/// `float_squared_rectifier format x`: `max(x, 0)²`, a [`Multiply`] of a
/// number above zero by itself; `+0` at and below zero, and `+∞` and the
/// NaN as they are.
pub struct SquaredRectifier<const P: usize, const W: usize>;

impl<const P: usize, const W: usize> Component for SquaredRectifier<P, W> {
    const NAME: &'static str = "float_squared_rectifier";
    type Arguments = (FloatFormat<P, W>, Float<P, W>);
    type Result = Float<P, W>;

    fn native<E: Evaluator>(
        evaluator: &mut E,
        ((), x): Passed<'_, Self>,
    ) -> Result<Floating<P, W>, E::Error> {
        match x.parts() {
            FloatParts::Finite { negative: false, .. } => {
                evaluator.apply::<Multiply<P, W>>((&(), x, x))
            }
            FloatParts::Infinite { negative: false } | FloatParts::NotANumber => Ok(*x),
            FloatParts::Zero { .. }
            | FloatParts::Finite { negative: true, .. }
            | FloatParts::Infinite { negative: true } => Ok(Floating::ZERO),
        }
    }
}
