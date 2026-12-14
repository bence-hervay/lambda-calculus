//! Values a native definition carries from one application to the next:
//! the result of one, an argument of the next, passed in a staged session
//! as the root of the application that returned it.

use std::fmt;
use std::ops::Deref;

use super::shared::TermCell;

/// How a result carried to the next application
/// ([`apply_carried`](super::Evaluator::apply_carried)) is passed there.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Carrying {
    /// Entered again from its value, as any other argument is.
    #[default]
    Entered,
    /// As the root of the reduction that returned it, held until the cell
    /// it was carried in is dropped: what the machine made of it, which
    /// the next application finds forced.
    Root,
}

/// A value passed with the [`TermCell`] the application that returned it
/// was given: what a [`Carried`](super::Carried) argument receives. It
/// reads as the value.
///
/// A native definition that feeds what one application returns to the
/// next, such as the page a loop shows its text on, gives each
/// application a new cell with
/// [`Evaluator::apply_carried`](super::Evaluator::apply_carried) and
/// passes its result with that cell to the next. A staged evaluator that
/// reduced the application keeps its root in the cell, and the next
/// application is passed that root rather than the value entered again;
/// once the cell is dropped, the root is let go of before the next
/// application. Without a root in the cell, the value is entered for its
/// application alone, as any other value is.
pub struct CarriedValue<'a, V> {
    value: &'a V,
    cell: &'a TermCell,
}

impl<'a, V> CarriedValue<'a, V> {
    /// `value`, returned by the application that was given `cell`.
    #[must_use]
    pub const fn new(value: &'a V, cell: &'a TermCell) -> Self {
        Self { value, cell }
    }

    /// The value.
    #[must_use]
    pub const fn value(&self) -> &'a V {
        self.value
    }

    /// The cell the application that returned it was given.
    pub(crate) const fn cell(&self) -> &'a TermCell {
        self.cell
    }
}

impl<V> Clone for CarriedValue<'_, V> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<V> Copy for CarriedValue<'_, V> {}

impl<V> Deref for CarriedValue<'_, V> {
    type Target = V;

    fn deref(&self) -> &V {
        self.value
    }
}

impl<V: fmt::Debug> fmt::Debug for CarriedValue<'_, V> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("CarriedValue").field("value", self.value).finish_non_exhaustive()
    }
}
