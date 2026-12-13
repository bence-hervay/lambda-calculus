//! `BitNet` b1.58 as components of the library, in floating point of any
//! format: binary64, the faithful one, and binary32, the cheap one.
//!
//! Every component is a [`Component`](crate::evaluation::Component) in
//! [`components`]: a term of the library and a native definition written
//! against an [`Evaluator`](crate::evaluation::Evaluator) of the
//! components it is made of, which are the float family's
//! [components](crate::components::float::components). The native
//! definitions follow the order of operations of `lambda-emulate`'s
//! `BitNet` pass, operation for operation, so that the native evaluator,
//! the terms and the pass agree to the bit: every operation rounds once,
//! and every sum is a left fold from `+0` in index order.
//!
//! The queries and the keys turn by halves: the checkpoints store a head
//! with entry `i` paired with entry `i + h/2`, and the ternary matrices
//! are applied as stored, so no row is permuted, which would change the
//! order of a score's sum. [`RotateHalves`] does it with the float
//! family's turn and a rotary table held as a constant, the cosines and
//! sines computed natively as for the Llama.
//!
//! Attention waits for an exponential of binary64 with a term; until then
//! the group has what a step needs besides it.

pub mod components;
#[cfg(test)]
mod tests;

use self::components::RotateHalves;
use crate::components::Naming;
use crate::evaluation::{Held, HeldName, native};
use crate::number::Floating;
use crate::reference::native::ternary;
use crate::typed::{Float, FloatFormat, Function3, Pair, Vector};

/// The entries of a vector of `N`, from a native definition that gives as
/// many.
fn entries<T, const N: usize>(entries: Vec<T>) -> [T; N] {
    entries.try_into().unwrap_or_else(|_| unreachable!("a definition gives an entry for each"))
}

/// A value held under the name of what it stands for in a check.
fn held<T>(value: T) -> Held<T> {
    Held::new(HeldName::new("argument"), value)
}

crate::component_group! {
    /// The components of `BitNet` b1.58 in floating point of any format,
    /// each checked against its native definition.
    pub struct BitNet {
        family: "model",
        group: "bitnet",
        names: Naming::Prefixed(&["model"]),
        definitions: include_str!("definitions.lam"),
    }

    /// `model_bitnet_rotate_halves format turns x`: every head of `x`, as wide as
    /// twice the table, its entry `i` turned with its entry `i + h/2` by
    /// the table's turn `i`.
    rotate_halves[P = 24, W = 8, T = 2, N = 9] = "model_bitnet_rotate_halves":
        Function3<
            FloatFormat<P, W>,
            Vector<Pair<Float<P, W>, Float<P, W>>, T>,
            Vector<Float<P, W>, N>,
            Vector<Float<P, W>, N>,
        >
        => ternary(
            |(): (), turns: [(Floating<P, W>, Floating<P, W>); T], x: [Floating<P, W>; N]| {
                let turned = native::<RotateHalves<P, W>>((&(), &held(turns.to_vec()), &x.to_vec()));
                entries::<_, N>(turned)
            },
        );
}
