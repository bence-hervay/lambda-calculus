//! The generator natively: the reference the terms are checked against,
//! itself checked against the values the C++ standard requires of
//! `std::minstd_rand`.

use crate::number::Natural;

/// The minimal standard generator of Park and Miller, with the multiplier
/// 48271, as C++ has it in `std::minstd_rand`: the next state is 48271
/// times the state, modulo the prime 2³¹ − 1, and the states are the
/// numbers it draws.
///
/// A state is any natural number, as the term's is: one from 1 to 2³¹ − 2
/// is one the generator goes through, zero stays zero, and the terms
/// agree with this reference on every state below 2³¹.
///
/// ```
/// use lambda_library::Natural;
/// use lambda_library::components::control::random::MinimalStandard;
///
/// let mut generator = MinimalStandard::seeded(&Natural::from(1_u64));
/// assert_eq!(generator.step(), &Natural::from(48_271_u64));
/// assert_eq!(generator.step(), &Natural::from(182_605_794_u64));
/// ```
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct MinimalStandard {
    /// The state, which is also the last number drawn.
    pub state: Natural,
}

impl MinimalStandard {
    /// The multiplier.
    pub const MULTIPLIER: u64 = 48_271;

    /// The modulus, the prime 2³¹ − 1.
    pub const MODULUS: u64 = (1 << 31) - 1;

    /// The bits a draw gives to [`bits`](Self::bits).
    pub const CHUNK: u64 = 24;

    /// The generator in the state `seed` starts it in, as `std::minstd_rand`
    /// is seeded: the seed modulo the modulus, or 1 for a multiple of it,
    /// whose state would stay zero.
    #[must_use]
    pub fn seeded(seed: &Natural) -> Self {
        let remainder = remainder(seed);
        let state = if remainder.is_zero() { Natural::one() } else { remainder };
        Self { state }
    }

    /// Steps to the next state and returns it: the number `std::minstd_rand`
    /// draws.
    pub fn step(&mut self) -> &Natural {
        let mut product = self.state.clone();
        product *= Natural::from(Self::MULTIPLIER);
        self.state = remainder(&product);
        &self.state
    }

    /// Draws 24 uniform bits. The next state less one is a number from 0 to
    /// 2³¹ − 3: below 127 · 2²⁴ it gives its low 24 bits, each value of
    /// them for 127 of its values, and above, where fewer than 2²⁴ numbers
    /// are left, the generator draws again.
    fn draw(&mut self) -> Natural {
        let top = Natural::one() << Self::CHUNK;
        loop {
            let less_one = self.step().predecessor();
            let mut reach = less_one.clone();
            reach += &top;
            if (reach >> 31).is_zero() {
                return less_one.low_bits(Self::CHUNK);
            }
        }
    }

    /// A uniform number of `width` bits: the low `width` bits of a draw of
    /// 24 bits for every 24 bits of the width and one for the rest, the
    /// first draw the lowest. A width of zero draws nothing.
    pub fn bits(&mut self, width: u64) -> Natural {
        let draws = width.div_ceil(Self::CHUNK);
        let mut number = Natural::zero();
        for draw in 0..draws {
            number += self.draw() << (draw * Self::CHUNK);
        }
        number.low_bits(width)
    }
}

/// `number` modulo 2³¹ − 1.
fn remainder(number: &Natural) -> Natural {
    let (_, remainder) =
        number.divide(&Natural::from(MinimalStandard::MODULUS)).expect("the modulus is not zero");
    remainder
}
