//! The machine's stack.

use lambda_term::TermId;

use super::heap::ThunkId;

/// What the machine will do with the result of its current work.
///
/// The first two frames belong to evaluation to weak head normal form; the
/// rest drive the read-back of a full normal form.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Frame {
    /// Apply the result to this argument.
    Argument(ThunkId),
    /// Store the result in this thunk, so that it is computed only once.
    Update(ThunkId),
    /// The result is the body of an abstraction being normalised: wrap it.
    Abstraction,
    /// An argument of a neutral head that is still to be normalised.
    SpineArgument(ThunkId),
    /// The normalised function part of an application, waiting for the
    /// normal form of its argument.
    SpineFunction(TermId),
    /// Remember the result as the normal form of this thunk.
    CacheNormalForm(ThunkId),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_is_one_word() {
        assert_eq!(size_of::<Frame>(), 8);
    }
}
