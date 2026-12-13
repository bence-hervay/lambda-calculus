//! A value with a definition applied to it: the application of the
//! definition to the value, a root nobody has normalised, made once and
//! passed to every application that takes it, the first of which forces
//! it. The definition is a [`Preparation`] named by a type, or one named
//! at run time ([`AppliedValue`]).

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

/// A value with a definition of the library applied to it, the definition
/// named at run time: what an [`AppliedBy`](super::AppliedBy) argument
/// receives. It reads as the value, and carries the definition's name, the
/// cell of the value's term and the cell of the applied root, which must
/// live as long as the value is held: a step for a value a native
/// definition passes, the constant's life for a row of a held constant.
pub struct AppliedValue<'a, V> {
    definition: &'static str,
    value: SharedValue<'a, V>,
    cell: &'a TermCell,
}

impl<'a, V> AppliedValue<'a, V> {
    /// `value` with the definition `definition` applied to it, whose
    /// applied root and term `cell` keeps.
    #[must_use]
    pub const fn new(
        definition: &'static str,
        value: SharedValue<'a, V>,
        cell: &'a TermCell,
    ) -> Self {
        Self { definition, value, cell }
    }

    /// The name of the definition applied.
    #[must_use]
    pub const fn definition(&self) -> &'static str {
        self.definition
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

    /// The cell of the applied term and root.
    pub(crate) const fn cell(&self) -> &'a TermCell {
        self.cell
    }
}

impl<V> Clone for AppliedValue<'_, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> Copy for AppliedValue<'_, V> {}

impl<V> Deref for AppliedValue<'_, V> {
    type Target = V;

    fn deref(&self) -> &V {
        self.value.value()
    }
}

impl<V: fmt::Debug> fmt::Debug for AppliedValue<'_, V> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AppliedValue")
            .field("definition", &self.definition)
            .field("value", &self.value)
            .finish_non_exhaustive()
    }
}
