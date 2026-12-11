//! Handles to nodes of a [`TermStore`](super::TermStore).

use std::fmt;
use std::num::NonZeroU32;

/// Handle to a term in a [`TermStore`](super::TermStore).
///
/// Within one store, two handles are equal exactly when the terms they denote
/// are structurally equal. A handle is meaningless in any other store.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TermId(NonZeroU32);

impl TermId {
    /// The handle of the node stored at `position` in the arena.
    ///
    /// # Panics
    ///
    /// Panics if the arena has outgrown the 32-bit handle space.
    pub(crate) fn from_position(position: usize) -> Self {
        let raw = u32::try_from(position + 1).expect("term store holds more than 2^32 - 2 nodes");
        Self(NonZeroU32::new(raw).expect("position + 1 is never zero"))
    }

    /// The position of the node in the arena.
    #[must_use]
    pub(crate) const fn position(self) -> usize {
        self.0.get() as usize - 1
    }

    /// The handle as a non-zero integer, for packing into compact structures.
    #[must_use]
    pub const fn to_raw(self) -> NonZeroU32 {
        self.0
    }

    /// Rebuilds a handle from [`TermId::to_raw`]. The caller is responsible for
    /// only passing values that came from the same store.
    #[must_use]
    pub const fn from_raw(raw: NonZeroU32) -> Self {
        Self(raw)
    }
}

impl fmt::Debug for TermId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "#{}", self.0)
    }
}
