//! The largest magnitude every quantity reached: what decides how many
//! bits the terms work with.

use super::error::Quantity;

/// The largest magnitude of every [`Quantity`] so far.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Magnitudes {
    largest: [u64; Quantity::ALL.len()],
}

impl Magnitudes {
    /// Notes that `quantity` took the value `value`.
    pub fn note(&mut self, quantity: Quantity, value: i128) {
        let magnitude = u64::try_from(value.unsigned_abs()).unwrap_or(u64::MAX);
        let slot = &mut self.largest[quantity as usize];
        *slot = (*slot).max(magnitude);
    }

    /// Notes every value of `values`.
    pub fn note_all(&mut self, quantity: Quantity, values: &[i64]) {
        for &value in values {
            self.note(quantity, i128::from(value));
        }
    }

    /// The largest magnitude `quantity` reached.
    #[must_use]
    pub const fn largest(&self, quantity: Quantity) -> u64 {
        self.largest[quantity as usize]
    }

    /// The bits of the largest magnitude, sign not included.
    #[must_use]
    pub const fn bits(&self, quantity: Quantity) -> u32 {
        64 - self.largest(quantity).leading_zeros()
    }

    /// The larger of the two at every quantity.
    #[must_use]
    pub fn merged(mut self, other: &Self) -> Self {
        for (mine, theirs) in self.largest.iter_mut().zip(other.largest) {
            *mine = (*mine).max(theirs);
        }
        self
    }
}
