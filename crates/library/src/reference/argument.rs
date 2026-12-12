//! Writing a native value down as an argument.

use crate::number::{Integer, Natural};

/// A Rust value that can be written where a native value of type `V` is
/// asked for as an argument: a `V` itself, or a machine number where the
/// native value is a number of any size.
///
/// This exists so that numbers can be written as plain literals wherever a
/// term is applied to one, whatever kind of numeral the term works on:
///
/// ```
/// use lambda_library::{Natural, StandardLibrary};
///
/// let StandardLibrary { mut library, components } = StandardLibrary::new();
/// let store = library.store_mut();
/// // A Church numeral's native value is a `u64` …
/// let unary = components.natural.church.add().apply_to(2, store).apply_to(3, store);
/// // … and a binary numeral's is a `Natural`.
/// let binary = components.natural.binary.add().apply_to(2, store).apply_to(3, store);
/// assert_eq!(unary.reference(), Ok(&5));
/// assert_eq!(binary.reference(), Ok(&Natural::from(5)));
/// ```
///
/// `Into` would not do: several integer types convert into a `u64`, so a
/// literal could not tell which of them it is.
pub trait NativeArgument<V> {
    /// The native value.
    fn into_native(self) -> V;
}

impl<V> NativeArgument<V> for V {
    fn into_native(self) -> V {
        self
    }
}

impl NativeArgument<Natural> for u64 {
    fn into_native(self) -> Natural {
        Natural::from(self)
    }
}

impl NativeArgument<Integer> for i64 {
    fn into_native(self) -> Integer {
        Integer::from(self)
    }
}

/// Machine numbers for a list of numbers of any size.
impl NativeArgument<Vec<Natural>> for Vec<u64> {
    fn into_native(self) -> Vec<Natural> {
        self.into_iter().map(Natural::from).collect()
    }
}

/// Machine numbers for a vector or a tuple of numbers of any size.
impl<const N: usize> NativeArgument<[Natural; N]> for [u64; N] {
    fn into_native(self) -> [Natural; N] {
        self.map(Natural::from)
    }
}

/// A machine number, or none, for an optional number of any size.
impl NativeArgument<Option<Natural>> for Option<u64> {
    fn into_native(self) -> Option<Natural> {
        self.map(Natural::from)
    }
}
