//! Strongly typed ways of counting binders.
//!
//! A variable occurrence can be located by its *index* (how many binders lie
//! between the occurrence and its own binder) or by the *level* of its binder
//! (how many binders enclose that binder). Converting between the two needs the
//! *depth* of the occurrence (how many binders enclose it). Keeping the three
//! apart in the type system removes the classic off-by-one family of bugs.

use std::fmt;

/// De Bruijn index: the number of binders between a variable occurrence and the
/// binder it refers to. `0` is the innermost enclosing binder.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Index(u32);

/// De Bruijn level: the position of a binder counted from the outside. `0` is
/// the outermost binder.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Level(u32);

/// A number of enclosing binders.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Depth(u32);

impl Index {
    /// The innermost binder.
    pub const ZERO: Self = Self(0);

    /// The largest representable index. One bit of the 32 is reserved so that
    /// per-node metadata fits in a single word.
    pub const MAX: Self = Self((1 << 31) - 2);

    /// Creates an index.
    ///
    /// # Panics
    ///
    /// Panics if `value` exceeds [`Index::MAX`]. Use [`Index::try_new`] for
    /// untrusted input.
    #[must_use]
    pub const fn new(value: u32) -> Self {
        assert!(value <= Self::MAX.0, "de Bruijn index exceeds Index::MAX");
        Self(value)
    }

    /// Creates an index, or returns `None` if `value` exceeds [`Index::MAX`].
    #[must_use]
    pub const fn try_new(value: u32) -> Option<Self> {
        if value <= Self::MAX.0 { Some(Self(value)) } else { None }
    }

    /// Wraps a value that was validated when it entered a store.
    pub(crate) const fn from_stored(value: u32) -> Self {
        Self(value)
    }

    /// The raw number of binders skipped.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// The level of the binder this index refers to, for an occurrence under
    /// `depth` binders. Returns `None` if the variable is free at that depth.
    #[must_use]
    pub const fn level_at(self, depth: Depth) -> Option<Level> {
        if self.0 < depth.0 { Some(Level(depth.0 - 1 - self.0)) } else { None }
    }

    /// The smallest depth at which this variable is bound.
    #[must_use]
    pub const fn binding_depth(self) -> Depth {
        Depth(self.0 + 1)
    }
}

impl Level {
    /// The outermost binder.
    pub const ZERO: Self = Self(0);

    /// Creates a level.
    ///
    /// # Panics
    ///
    /// Panics if `value` exceeds [`Index::MAX`].
    #[must_use]
    pub const fn new(value: u32) -> Self {
        assert!(value <= Index::MAX.0, "de Bruijn level exceeds Index::MAX");
        Self(value)
    }

    /// The raw position counted from the outermost binder.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// The depth at which the binder of this level stands: the number of
    /// binders around it. The inverse of [`Depth::next_level`].
    #[must_use]
    pub const fn binder_depth(self) -> Depth {
        Depth(self.0)
    }

    /// The depth of the body of the binder of this level: one more than the
    /// [depth of the binder itself](Self::binder_depth).
    #[must_use]
    pub const fn body_depth(self) -> Depth {
        Depth(self.0 + 1)
    }

    /// The index that refers to this binder from an occurrence under `depth`
    /// binders.
    ///
    /// # Panics
    ///
    /// Panics if the binder is not in scope at `depth`.
    #[must_use]
    pub const fn index_at(self, depth: Depth) -> Index {
        assert!(self.0 < depth.0, "level is not in scope at this depth");
        Index(depth.0 - 1 - self.0)
    }
}

impl Depth {
    /// No enclosing binders: the top of a term.
    pub const ZERO: Self = Self(0);

    /// The largest representable depth.
    pub const MAX: Self = Self(Index::MAX.0 + 1);

    /// Creates a depth.
    ///
    /// # Panics
    ///
    /// Panics if `value` exceeds [`Depth::MAX`].
    #[must_use]
    pub const fn new(value: u32) -> Self {
        assert!(value <= Self::MAX.0, "binder depth exceeds Depth::MAX");
        Self(value)
    }

    /// The raw number of enclosing binders.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// The depth just inside one more binder.
    ///
    /// # Panics
    ///
    /// Panics if the result would exceed [`Depth::MAX`].
    #[must_use]
    pub const fn inside_binder(self) -> Self {
        Self::new(self.0 + 1)
    }

    /// The depth just outside the innermost binder; [`Depth::ZERO`] stays put.
    #[must_use]
    pub const fn outside_binder(self) -> Self {
        Self(self.0.saturating_sub(1))
    }

    /// The level that a binder introduced at this depth receives.
    #[must_use]
    pub const fn next_level(self) -> Level {
        Level(self.0)
    }
}

impl fmt::Display for Index {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl fmt::Display for Level {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

impl fmt::Display for Depth {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_and_level_are_mirror_images_within_a_depth() {
        let depth = Depth::new(5);
        for raw in 0..5 {
            let level = Index::new(raw).level_at(depth).expect("bound variable");
            assert_eq!(level.get(), 4 - raw);
            assert_eq!(level.index_at(depth), Index::new(raw));
        }
    }

    #[test]
    fn an_index_reaching_past_the_depth_is_free() {
        assert_eq!(Index::new(3).level_at(Depth::new(3)), None);
        assert_eq!(Index::new(0).level_at(Depth::ZERO), None);
    }

    #[test]
    fn binding_depth_is_one_more_than_the_index() {
        assert_eq!(Index::ZERO.binding_depth(), Depth::new(1));
        assert_eq!(Index::MAX.binding_depth(), Depth::MAX);
    }

    #[test]
    fn limits_are_enforced() {
        assert_eq!(Index::try_new(Index::MAX.get()), Some(Index::MAX));
        assert_eq!(Index::try_new(Index::MAX.get() + 1), None);
        assert_eq!(Depth::ZERO.outside_binder(), Depth::ZERO);
        assert_eq!(Depth::new(2).inside_binder().outside_binder(), Depth::new(2));
        assert_eq!(Depth::new(7).next_level(), Level::new(7));
    }

    #[test]
    fn a_level_converts_to_the_depths_around_its_binder() {
        for raw in [0, 1, 7, Index::MAX.get()] {
            let level = Level::new(raw);
            assert_eq!(level.binder_depth(), Depth::new(raw));
            assert_eq!(level.binder_depth().next_level(), level);
            assert_eq!(level.body_depth(), level.binder_depth().inside_binder());
            // The binder is the nearest one for an occurrence right inside it.
            assert_eq!(level.index_at(level.body_depth()), Index::ZERO);
        }
        assert_eq!(Level::new(Index::MAX.get()).body_depth(), Depth::MAX);
        assert_eq!(Depth::new(5).next_level().binder_depth(), Depth::new(5));
    }

    #[test]
    fn indices_levels_and_depths_display_as_their_numbers() {
        assert_eq!(Index::new(3).to_string(), "3");
        assert_eq!(Level::new(4).to_string(), "4");
        assert_eq!(Depth::new(5).to_string(), "5");
        assert_eq!(Depth::MAX.to_string(), Index::MAX.get().saturating_add(1).to_string());
    }

    #[test]
    #[should_panic(expected = "not in scope")]
    fn a_level_outside_the_depth_has_no_index() {
        let _ = Level::new(2).index_at(Depth::new(2));
    }
}
