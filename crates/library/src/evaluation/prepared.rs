//! A value prepared by a definition: the application of the definition to
//! the value, a root nobody has normalised, made once and passed to every
//! application that takes it, the first of which forces it.

use std::fmt;
use std::ops::Deref;

use super::shared::{SharedValue, TermCell};
use crate::encoding::Encoding;

/// A definition of the library that takes a value of the encoding
/// [`Input`](Self::Input) and makes of it what many applications read: a
/// vector made into what every row of a matrix reads of it.
pub trait Preparation: 'static {
    /// The name of the definition.
    const NAME: &'static str;
    /// The encoding of the value it prepares.
    type Input: Encoding;
}

/// A value passed prepared: what a [`PreparedBy`](super::PreparedBy)
/// argument receives. It reads as the value, and carries the cell of the
/// value's term and the cell of the prepared root.
pub struct PreparedValue<'a, V> {
    value: SharedValue<'a, V>,
    cell: &'a TermCell,
}

impl<'a, V> PreparedValue<'a, V> {
    /// `value` prepared, whose prepared root and term `cell` keeps: a
    /// value a native definition passes prepared to many applications.
    #[must_use]
    pub const fn new(value: SharedValue<'a, V>, cell: &'a TermCell) -> Self {
        Self { value, cell }
    }

    /// The value, with the cell of its own term.
    #[must_use]
    pub const fn shared(&self) -> SharedValue<'a, V> {
        self.value
    }

    /// The value.
    #[must_use]
    pub const fn value(&self) -> &'a V {
        self.value.value()
    }

    /// The cell of the prepared term and root.
    pub(crate) const fn cell(&self) -> &'a TermCell {
        self.cell
    }
}

impl<V> Clone for PreparedValue<'_, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> Copy for PreparedValue<'_, V> {}

impl<V> Deref for PreparedValue<'_, V> {
    type Target = V;

    fn deref(&self) -> &V {
        self.value.value()
    }
}

impl<V: fmt::Debug> fmt::Debug for PreparedValue<'_, V> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("PreparedValue").field("value", &self.value).finish_non_exhaustive()
    }
}
