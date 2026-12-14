//! Elementary functions of floats, each a fixed algorithm built from the
//! format's own operations, so that its native reference is the same
//! sequence of operations and the term equals it bit for bit.
//!
//! `float32_exp` is the exponential of binary32 by the algorithm of
//! [`exponential`](crate::number::float::exponential): four
//! multiplications, five additions, a table of 1024 entries and a scaling
//! by a power of two. It is not correctly rounded, and differs from the
//! host's `expf` by up to three units in the last place on some inputs.
//!
//! `float64_exp` is the exponential of binary64 by the algorithm of
//! [`exponential::binary64`](crate::number::float::exponential::binary64):
//! seven multiplications, seven additions, a table of 2048 entries and a
//! scaling. It is at most a unit from the correctly rounded value, and
//! is the exponential of the binary64 softmax and attention head.
//!
//! `float8_exp` is the exponential of the 8-bit format, correctly
//! rounded: the table of
//! [`exponential::float8`](crate::number::float::exponential::float8),
//! every result of a pattern, read by the bits of the argument's exponent
//! and then of its significand, and cut short where a row or a branch
//! has one result. It is small enough to watch reduce in normal order.

mod generate;
mod laws;
#[cfg(test)]
mod tests;

use std::sync::LazyLock;

use crate::component_group;
use crate::components::Naming;
use crate::number::Floating;
use crate::reference::native::unary;
use crate::typed::{Float, Function};

/// The text of the group, its table written from the native one.
static DEFINITIONS: LazyLock<String> = LazyLock::new(generate::definitions);

component_group! {
    /// Elementary functions.
    pub struct FloatElementary {
        family: "float",
        group: "elementary",
        names: Naming::Prefixed(&["float"]),
        definitions: DEFINITIONS.as_str(),
        laws: laws::laws,
    }

    /// `eˣ` in binary32, by the fixed algorithm of the module.
    exp = "float32_exp": Function<Float<24, 8>, Float<24, 8>>
        => unary(|x: Floating<24, 8>| x.exp());

    /// `eˣ` in binary64, by the fixed algorithm of the module.
    exp_binary64 = "float64_exp": Function<Float<53, 11>, Float<53, 11>>
        => unary(|x: Floating<53, 11>| x.exp());

    /// `eˣ` in float8, correctly rounded, from the table of the module.
    exp_float8 = "float8_exp": Function<Float<4, 4>, Float<4, 4>>
        => unary(|x: Floating<4, 4>| x.exp());
}
