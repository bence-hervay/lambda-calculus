//! The formats, the constructors of floats, and their signs.
//!
//! A format is a term, `float_format p w`, and the five of the
//! [table](crate::number::float) have names: [`float32`](FloatFormats::float32)
//! and the others. The operations of the family take one first.

#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::Naming;
use crate::library::Library;
use crate::number::Floating;
use crate::reference::Specified;
use crate::reference::native::{binary, unary};
use crate::typed::{Boolean, Church, Float, FloatFormat, Function, Function2};

/// The precision and the exponent width of the format a component is
/// checked at, as the arguments of [`float_format`](FloatFormats::format).
fn parameters<const P: usize, const W: usize>(
    library: &mut Library,
) -> crate::reference::Supply<(Specified<Church>, Specified<Church>)> {
    let store = library.store_mut();
    Ok(vec![(Specified::value(P as u64, store), Specified::value(W as u64, store))])
}

component_group! {
    /// The formats of floats, their constructors and their signs.
    pub struct FloatFormats {
        family: "float",
        group: "formats",
        names: Naming::Prefixed(&["float", "bfloat"]),
        definitions: include_str!("definitions.lam"),
    }

    /// The format of precision `p` and exponent width `w`, both Church
    /// numerals: the precision counts the leading one of the significand,
    /// so binary32 is `float_format 24 8`. The type holds them to `P` and
    /// `W`, and the component is checked with those alone.
    format[P = 24, W = 8] = "float_format": Function2<Church, Church, FloatFormat<P, W>>
        => binary(|precision: u64, exponent_width: u64| {
            ((precision, exponent_width) == (P as u64, W as u64)).then_some(())
        }), checked with parameters::<P, W>;

    /// IEEE 754 binary16, half precision: `float_format 11 5`.
    float16 = "float16": FloatFormat<11, 5> => ();

    /// bfloat16, the exponent of binary32 with eight bits of precision:
    /// `float_format 8 8`.
    bfloat16 = "bfloat16": FloatFormat<8, 8> => ();

    /// IEEE 754 binary32, single precision: `float_format 24 8`.
    float32 = "float32": FloatFormat<24, 8> => ();

    /// IEEE 754 binary64, double precision: `float_format 53 11`.
    float64 = "float64": FloatFormat<53, 11> => ();

    /// The 8-bit format of the rules of IEEE 754, four bits of exponent
    /// and a precision of four, small enough to watch a term of it reduce:
    /// `float_format 4 4`.
    float8 = "float8": FloatFormat<4, 4> => ();

    /// +0, in every format.
    zero[P = 24, W = 8] = "float_zero": Float<P, W> => Floating::ZERO;

    /// +∞, in every format.
    infinity[P = 24, W = 8] = "float_infinity": Float<P, W> => Floating::INFINITY;

    /// The NaN, in every format.
    nan[P = 24, W = 8] = "float_nan": Float<P, W> => Floating::NAN;

    /// Whether a number is the NaN.
    is_nan[P = 24, W = 8] = "float_is_nan": Function<Float<P, W>, Boolean>
        => unary(|number: Floating<P, W>| number.is_nan());

    /// The number with the other sign; the NaN stays the NaN.
    negate[P = 24, W = 8] = "float_negate": Function<Float<P, W>, Float<P, W>>
        => unary(|number: Floating<P, W>| number.negate());

    /// The number without its sign; the NaN stays the NaN.
    absolute[P = 24, W = 8] = "float_absolute": Function<Float<P, W>, Float<P, W>>
        => unary(|number: Floating<P, W>| number.absolute());
}
