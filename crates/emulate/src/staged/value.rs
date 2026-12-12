//! A value between two steps.

use lambda_library::{Encoding, Typed};
use lambda_term::TermStore;

/// The value a step hands to the next: natively, and as its canonical
/// term where a step reduced it, so that the next reduces what the one
/// before left.
pub struct Staged<T: Encoding> {
    value: T::Value,
    term: Option<Typed<T>>,
}

impl<T: Encoding> Staged<T> {
    /// A value that has no term yet: the input of a run, or the result of a
    /// native step.
    #[must_use]
    pub const fn native(value: T::Value) -> Self {
        Self { value, term: None }
    }

    /// A value and the normal form that stands for it.
    #[must_use]
    pub(super) const fn reduced(value: T::Value, term: Typed<T>) -> Self {
        Self { value, term: Some(term) }
    }

    /// The value.
    #[must_use]
    pub const fn value(&self) -> &T::Value {
        &self.value
    }

    /// The value, taken.
    #[must_use]
    pub fn into_value(self) -> T::Value {
        self.value
    }

    /// The canonical term of the value, encoded now if no step reduced to
    /// it.
    pub fn term(&mut self, store: &mut TermStore) -> Typed<T> {
        *self.term.get_or_insert_with(|| T::encode(&self.value, store))
    }
}
