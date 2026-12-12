//! The functions of the float pass that IEEE 754 leaves to a library: the
//! exponential, the power, the cosine and the sine.
//!
//! Every other operation of the pass (add, subtract, multiply, divide,
//! square root) is correctly rounded, so any two implementations agree on
//! it to the bit. These four are not: the C library's `expf` and the one
//! the floating-point family of `lambda-library` defines from float
//! operations differ in the last bit now and then, and the pass follows
//! whichever it is given. [`Mathematics`] names the choices.

use lambda_library::Floating;
use lambda_term::option::named_option;

/// Where the exponential, power, cosine and sine of the float pass come
/// from.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Mathematics {
    /// The host's `f32` functions, which are the platform's C library's
    /// (`expf`, `powf`, `cosf`, `sinf`): what llama2.c's `run` calls, and
    /// so what reproduces it to the bit on the same platform.
    #[default]
    Host,
    /// Each function in `f64` by the host and rounded once to `f32`: the
    /// correctly rounded value, but for the rare argument whose `f64`
    /// result lies within an `f64` rounding of an `f32` midpoint. A second
    /// opinion that shows how far the last bit of these functions moves
    /// the logits.
    Double,
    /// The exponential the library defines, [`Floating::exp`]: a fixed
    /// sequence of binary32 operations, which its term `float32_exp`
    /// computes bit for bit, so that every operation of the pass on a
    /// stream has a term. The power, cosine and sine are the host's: only
    /// the rotary angles read them, which depend on the position and the
    /// model alone, constants of the model computed once. The choice of
    /// the exact route, the float pass reduced as terms.
    Defined,
}

named_option! {
    Mathematics: "mathematics" {
        Host => "host",
        Double => "double",
        Defined => "defined",
    }
}

impl Mathematics {
    /// `e^x`.
    #[must_use]
    pub fn exp(self, x: f32) -> f32 {
        match self {
            Self::Host => x.exp(),
            Self::Double => f64::from(x).exp() as f32,
            Self::Defined => Floating::<24, 8>::from_f32(x).exp().to_f32(),
        }
    }

    /// `base^exponent`.
    #[must_use]
    pub fn power(self, base: f32, exponent: f32) -> f32 {
        match self {
            Self::Host | Self::Defined => base.powf(exponent),
            Self::Double => f64::from(base).powf(f64::from(exponent)) as f32,
        }
    }

    /// The cosine of `x` radians.
    #[must_use]
    pub fn cos(self, x: f32) -> f32 {
        match self {
            Self::Host | Self::Defined => x.cos(),
            Self::Double => f64::from(x).cos() as f32,
        }
    }

    /// The sine of `x` radians.
    #[must_use]
    pub fn sin(self, x: f32) -> f32 {
        match self {
            Self::Host | Self::Defined => x.sin(),
            Self::Double => f64::from(x).sin() as f32,
        }
    }
}
