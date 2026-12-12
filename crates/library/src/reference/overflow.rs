//! A native value that the reference cannot hold.

use std::fmt;

/// A reference was asked for a value that its native type cannot hold.
///
/// A term computes with numbers of any size. A reference that counts in
/// `u64`, as those of the Church numerals do, cannot always follow, and
/// says so with this error instead of wrapping around or stopping the
/// program. The term may well be right; the reference has no opinion.
///
/// ```
/// use lambda_library::reference::{IntoReference, ReferenceOverflow};
///
/// let sum: Result<u64, ReferenceOverflow> = u64::MAX.checked_add(1).into_reference();
/// assert_eq!(sum, Err(ReferenceOverflow { native_type: "u64" }));
/// assert_eq!(
///     sum.unwrap_err().to_string(),
///     "the reference cannot hold the result in its native type (u64)"
/// );
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ReferenceOverflow {
    /// The name of the native type that was too small, for the message.
    pub native_type: &'static str,
}

impl fmt::Display for ReferenceOverflow {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "the reference cannot hold the result in its native type ({})",
            self.native_type
        )
    }
}

impl std::error::Error for ReferenceOverflow {}

/// What a native function may return for a result of type `T`: the result
/// itself if it always has one, an `Option` as the `checked_` operations of
/// the standard library give it, or a `Result` that already says
/// [`ReferenceOverflow`].
///
/// The helpers of [`native`](super::native) accept all three, so that a
/// reference is written the way its arithmetic comes:
///
/// ```
/// use lambda_library::reference::native::binary;
/// use lambda_library::typed::{Church, Function2, NativeFunction};
///
/// let maximum: NativeFunction<Church, lambda_library::typed::Function<Church, Church>> =
///     binary(|left: u64, right: u64| left.max(right));
/// let add: <Function2<Church, Church, Church> as lambda_library::typed::TermType>::Value =
///     binary(|left: u64, right: u64| left.checked_add(right));
/// assert_eq!(maximum(3)?(4), Ok(4));
/// assert_eq!(add(3)?(4), Ok(7));
/// assert!(add(u64::MAX)?(4).is_err());
/// # Ok::<(), lambda_library::reference::ReferenceOverflow>(())
/// ```
pub trait IntoReference<T> {
    /// The result, or the statement that the native type cannot hold it.
    ///
    /// # Errors
    ///
    /// Fails if there is no result to hold.
    fn into_reference(self) -> Result<T, ReferenceOverflow>;
}

impl<T> IntoReference<T> for T {
    fn into_reference(self) -> Result<T, ReferenceOverflow> {
        Ok(self)
    }
}

impl<T> IntoReference<T> for Option<T> {
    fn into_reference(self) -> Result<T, ReferenceOverflow> {
        self.ok_or(ReferenceOverflow { native_type: std::any::type_name::<T>() })
    }
}

impl<T> IntoReference<T> for Result<T, ReferenceOverflow> {
    fn into_reference(self) -> Result<T, ReferenceOverflow> {
        self
    }
}
