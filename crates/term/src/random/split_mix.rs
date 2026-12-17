//! Steele, Lea and Flood's `SplitMix64`.

use super::unit_of;

/// Steele, Lea and Flood's `SplitMix64`: each draw adds the golden ratio's
/// 64 bits to the state and mixes the sum by two multiplications, each
/// after an exclusive-or with a shifted copy, and a last exclusive-or.
/// Any seed starts it, zero included.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// The generator seeded with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// The next 64 bits.
    pub const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut mixed = self.state;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        mixed ^ (mixed >> 31)
    }

    /// The next number from 0 up to 1, from the top 53 bits of a draw.
    pub fn next_unit(&mut self) -> f64 {
        unit_of(self.next_u64())
    }
}
