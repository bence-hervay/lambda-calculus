//! The table of rotary positions that a legacy checkpoint carries.

use crate::model::WrongEntryCount;

/// The cosines and sines of every position's angle for every pair of a
/// head, as the checkpoint stores them: `context` rows of `pairs` entries.
///
/// llama2.c's exporter computes them in the training framework, and
/// readers may use them or compute their own; the
/// [float forward pass](crate::float) computes its own, and this table is
/// kept to compare with.
#[derive(Clone, PartialEq, Debug)]
pub struct StoredRotary {
    pairs: usize,
    cosines: Vec<f32>,
    sines: Vec<f32>,
}

impl StoredRotary {
    /// The table of `pairs` entries a position, given position after
    /// position.
    ///
    /// # Errors
    ///
    /// Fails unless both lists have the same whole number of rows of
    /// `pairs` entries.
    pub fn new(pairs: usize, cosines: Vec<f32>, sines: Vec<f32>) -> Result<Self, WrongEntryCount> {
        let fits = |entries: &[f32]| pairs != 0 && entries.len().is_multiple_of(pairs);
        if fits(&cosines) && cosines.len() == sines.len() {
            Ok(Self { pairs, cosines, sines })
        } else {
            let rows = if pairs == 0 { 0 } else { cosines.len().div_ceil(pairs) };
            Err(WrongEntryCount { rows, columns: pairs, entries: sines.len() })
        }
    }

    /// The pairs of a head.
    #[must_use]
    pub const fn pairs(&self) -> usize {
        self.pairs
    }

    /// The positions the table covers.
    #[must_use]
    pub fn positions(&self) -> usize {
        self.cosines.len() / self.pairs
    }

    /// Every cosine, position after position.
    #[must_use]
    pub fn cosines(&self) -> &[f32] {
        &self.cosines
    }

    /// Every sine, position after position.
    #[must_use]
    pub fn sines(&self) -> &[f32] {
        &self.sines
    }
}
