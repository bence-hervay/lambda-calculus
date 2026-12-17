//! Marsaglia's xorshift on 64 bits.

use super::unit_of;

/// Marsaglia's xorshift on 64 bits, with the shifts 13, 7 and 17: each
/// draw shifts the state left by 13, right by 7 and left by 17, takes the
/// exclusive-or of the state and each shifted copy in turn, and is the
/// state that results.
///
/// Every state but zero comes back only after all 2⁶⁴ − 1 of them; zero
/// draws only zeros, so a seed that may be zero is made odd first.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Xorshift {
    state: u64,
}

impl Xorshift {
    /// The generator in `state`, which must not be zero.
    #[must_use]
    pub const fn new(state: u64) -> Self {
        Self { state }
    }

    /// The next 64 bits.
    pub const fn next_u64(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    /// The next number from 0 up to 1, from the top 53 bits of a draw.
    pub fn next_unit(&mut self) -> f64 {
        unit_of(self.next_u64())
    }
}
