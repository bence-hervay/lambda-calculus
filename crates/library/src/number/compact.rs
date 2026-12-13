//! Integers held as compactly as they fit: a run of them in the narrowest
//! of sixteen bits, thirty-two bits or [`Integer`]s that holds every one.

use super::Integer;

/// A run of integers in the narrowest of sixteen bits, thirty-two bits or
/// [`Integer`]s that holds every one of them: weights of twelve or
/// fourteen bits take two bytes each, not an [`Integer`] and its digits.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) enum CompactIntegers {
    /// Every one fits sixteen bits.
    Narrow(Box<[i16]>),
    /// Every one fits thirty-two bits, and one does not fit sixteen.
    Wide(Box<[i32]>),
    /// One does not fit thirty-two bits.
    Integers(Box<[Integer]>),
}

impl CompactIntegers {
    /// `values`, as compactly as they fit.
    pub(crate) fn new(values: &[Integer]) -> Self {
        if let Some(narrow) = values.iter().map(small).collect::<Option<Box<[i16]>>>() {
            return Self::Narrow(narrow);
        }
        match values.iter().map(small).collect::<Option<Box<[i32]>>>() {
            Some(wide) => Self::Wide(wide),
            None => Self::Integers(values.into()),
        }
    }

    /// `values`, given as machine integers, as compactly as they fit: no
    /// [`Integer`] is made for a value that fits thirty-two bits.
    pub(crate) fn from_small<T: Copy + Into<i64>>(values: &[T]) -> Self {
        let narrowed = |value: &T| i16::try_from((*value).into()).ok();
        if let Some(narrow) = values.iter().map(narrowed).collect::<Option<Box<[i16]>>>() {
            return Self::Narrow(narrow);
        }
        let widened = |value: &T| i32::try_from((*value).into()).ok();
        match values.iter().map(widened).collect::<Option<Box<[i32]>>>() {
            Some(wide) => Self::Wide(wide),
            None => {
                Self::Integers(values.iter().map(|&value| Integer::from(value.into())).collect())
            }
        }
    }

    /// The number of values.
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Narrow(values) => values.len(),
            Self::Wide(values) => values.len(),
            Self::Integers(values) => values.len(),
        }
    }

    /// The values, as integers.
    pub(crate) fn integers(&self) -> Vec<Integer> {
        match self {
            Self::Narrow(values) => {
                values.iter().map(|&value| Integer::from(i64::from(value))).collect()
            }
            Self::Wide(values) => {
                values.iter().map(|&value| Integer::from(i64::from(value))).collect()
            }
            Self::Integers(values) => values.to_vec(),
        }
    }

    /// The number of bits of the largest magnitude among the values: none
    /// if every one is zero.
    pub(crate) fn magnitude_bits(&self) -> u64 {
        match self {
            Self::Narrow(values) => {
                let magnitudes = values.iter().fold(0, |bits, value| bits | value.unsigned_abs());
                u64::from(u16::BITS - magnitudes.leading_zeros())
            }
            Self::Wide(values) => {
                let magnitudes = values.iter().fold(0, |bits, value| bits | value.unsigned_abs());
                u64::from(u32::BITS - magnitudes.leading_zeros())
            }
            Self::Integers(values) => values.iter().map(Integer::magnitude_bits).max().unwrap_or(0),
        }
    }

    /// The bytes the values take on the heap.
    pub(crate) fn heap_bytes(&self) -> usize {
        match self {
            Self::Narrow(values) => size_of_val::<[i16]>(values),
            Self::Wide(values) => size_of_val::<[i32]>(values),
            Self::Integers(values) => {
                size_of_val::<[Integer]>(values)
                    + values.iter().map(Integer::heap_bytes).sum::<usize>()
            }
        }
    }
}

/// `value` in the type `T`, if it fits.
fn small<T: TryFrom<i64>>(value: &Integer) -> Option<T> {
    i64::try_from(value).ok().and_then(|value| T::try_from(value).ok())
}
