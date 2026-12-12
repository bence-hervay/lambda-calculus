//! Random numbers: a seeded generator whose steps a loop can take beside
//! the rest of its state.
//!
//! The generator is the minimal standard generator of Park and Miller with
//! the multiplier 48271, which C++ has as `std::minstd_rand`: a state is a
//! binary numeral from 1 to 2³¹ − 2, and the next state is 48271 times it,
//! modulo the prime 2³¹ − 1. [`MinimalStandard`] is the native reference,
//! and the tests hold it, and the terms, to the 10 000th number that the
//! C++ standard requires of `std::minstd_rand`, so that the first numbers
//! drawn are checked against numbers published elsewhere.
//!
//! * `random_seed s` is the state a seed starts in: `s` modulo 2³¹ − 1, or
//!   1 for a multiple of it.
//! * `random_next x` is the next state: the number the generator draws.
//! * `random_bits w x` is a uniform number of `w` bits, for a Church
//!   numeral `w`, and the state after it, as a pair evaluated to the last
//!   bit of both, so that a strict loop such as `loop_repeat_strict` with
//!   `force_pair force_binary force_binary` keeps nothing from one round
//!   to the next. The number is made of draws of 24 bits, one for every 24
//!   bits of the width and one for the rest: a draw takes the low 24 bits
//!   of the state less one, and draws again in the top run of states that
//!   holds fewer than 2²⁴ of them, about one draw in 128, so that every
//!   number of `w` bits is exactly as likely as every other. A sampler
//!   that needs a number of 32 bits a token takes `random_bits 32`, two
//!   draws.
//!
//! ```
//! use lambda_library::typed::number::Binary;
//! use lambda_library::{Natural, StandardLibrary};
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let random = components.control.random;
//! let state = library.encode::<Binary>(&Natural::from(1_u64));
//! let next = random.next().term().apply(state, library.store_mut());
//! assert_eq!(library.evaluate(next, Fuel::DEFAULT), Ok(Natural::from(48_271_u64)));
//! ```
//!
//! # What it costs
//!
//! The arithmetic of a fixed width is done by four helpers, so that words
//! of a fixed width can take it over: `_random_product`, the product of
//! the multiplier and a state, below 2⁴⁷; `_random_low` and
//! `_random_high`, the bits of a number below a width and from it up; and
//! `_random_add`, a sum below 2³². The product is most of a draw.
//!
//! A draw multiplies a state of 31 bits by a constant of 16 and reduces
//! the product, which takes a few thousand beta-steps; a number of `w`
//! bits takes one draw for every 24 bits, and its cost is stated by a law
//! of the group in the number of draws. A strict loop of draws keeps the
//! same memory however many rounds it runs, which a law of the group
//! states too.
//!
//! A generator by shifts and exclusive-or was measured beside it on the
//! same numerals: a step of Marsaglia's xorshift on 32 bits costs about
//! three fifths of a step of this one, and grows with the width of the
//! word where a product grows with its square. The difference is a few
//! hundred beta-steps against the hundred million of a model's token, and
//! no published values to check xorshift against were at hand; L'Ecuyer's
//! combined generator `taus88`, which a published library implements,
//! takes three steps of that kind and two more exclusive-ors, nearly
//! twice a step of this one.

mod laws;
mod native;
#[cfg(test)]
mod tests;

pub use self::native::MinimalStandard;
use crate::component_group;
use crate::components::Naming;
use crate::library::Library;
use crate::number::Natural;
use crate::reference::Specified;
use crate::reference::native::{binary, unary};
use crate::typed::number::Binary;
use crate::typed::{Church, Function, Function2, Pair};

component_group! {
    /// A seeded generator of uniform numbers.
    pub struct Randoms {
        family: "control",
        group: "random",
        names: Naming::Prefixed(&["random"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// The state a seed starts the generator in: the seed modulo 2³¹ − 1,
    /// or 1 for a multiple of it.
    seed = "random_seed": Function<Binary, Binary>
        => unary(|seed: Natural| MinimalStandard::seeded(&seed).state);

    /// The next state of a state below 2³¹, which is the number the
    /// generator draws.
    next = "random_next": Function<Binary, Binary>
        => unary(|state: Natural| {
            let mut generator = MinimalStandard { state };
            generator.step().clone()
        }),
        checked with |library: &mut Library| {
            let store = library.store_mut();
            Ok(states().into_iter().map(|state| (Specified::value(state, store),)).collect())
        };

    /// A uniform number of as many bits as the Church numeral says, and the
    /// state after it, both evaluated.
    bits = "random_bits": Function2<Church, Binary, Pair<Binary, Binary>>
        => binary(|width: u64, state: Natural| {
            let mut generator = MinimalStandard { state };
            let number = generator.bits(width);
            (number, generator.state)
        }),
        checked with |library: &mut Library| {
            let store = library.store_mut();
            let mut supply = Vec::new();
            for width in [0, 1, 8, 24, 25, 32, 50] {
                for state in states() {
                    supply.push((Specified::value(width, store), Specified::value(state, store)));
                }
            }
            Ok(supply)
        };
}

/// States the components are checked on: the first, the last, one in
/// between, and one whose draw falls in the top run and is drawn again.
fn states() -> Vec<Natural> {
    [1, MinimalStandard::MODULUS - 1, 123_456_789, redrawn()]
        .into_iter()
        .map(Natural::from)
        .collect()
}

/// The first state whose next draw of 24 bits falls in the top run.
pub(super) fn redrawn() -> u64 {
    let top = MinimalStandard::MODULUS + 1 - (1 << MinimalStandard::CHUNK);
    (1..)
        .find(|&state| state * MinimalStandard::MULTIPLIER % MinimalStandard::MODULUS > top)
        .expect("some state draws into the top run")
}
