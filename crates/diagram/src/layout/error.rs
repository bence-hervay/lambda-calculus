//! The ways a term can be too large to lay out.

use std::fmt;

use lambda_term::TermId;

use super::extent::{AtLeast, Extent, largest_dimensions};
use super::limit::SegmentLimit;
use crate::diagram::Style;

/// A term whose diagram was refused, and the [`Extent`] that diagram would
/// have.
///
/// The extent is computed from the term as a graph, so a refusal is quick
/// even when the diagram would be astronomically large, and nothing large
/// has been allocated when it is returned.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LayoutError {
    /// The diagram would consist of more segments than the
    /// [`SegmentLimit`] allows.
    TooManySegments {
        /// The term that was to be laid out.
        term: TermId,
        /// The size of its diagram.
        extent: Extent,
        /// The limit that was in force.
        limit: SegmentLimit,
    },
    /// The picture would be larger than the largest there can be: wider
    /// than `u32::MAX` pixels, which is where columns end, or nested deeper
    /// than [`Depth::MAX`](lambda_term::Depth::MAX) bands, which is
    /// `u32::MAX` rows in the standard style and two rows fewer in the
    /// alternative style.
    TooLarge {
        /// The term that was to be laid out.
        term: TermId,
        /// The size of its diagram.
        extent: Extent,
        /// The style it was to be laid out in.
        style: Style,
    },
    /// The list of segments is within the limit that was given but could
    /// not be allocated.
    OutOfMemory {
        /// The term that was to be laid out.
        term: TermId,
        /// The size of its diagram.
        extent: Extent,
    },
}

impl LayoutError {
    /// The term that was refused.
    #[must_use]
    pub const fn term(&self) -> TermId {
        match *self {
            Self::TooManySegments { term, .. }
            | Self::TooLarge { term, .. }
            | Self::OutOfMemory { term, .. } => term,
        }
    }

    /// The size of the diagram that was refused.
    #[must_use]
    pub const fn extent(&self) -> Extent {
        match *self {
            Self::TooManySegments { extent, .. }
            | Self::TooLarge { extent, .. }
            | Self::OutOfMemory { extent, .. } => extent,
        }
    }
}

impl fmt::Display for LayoutError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TooManySegments { term, extent, limit } => write!(
                formatter,
                "the diagram of term {term:?} consists of {} segments, \
                 more than the limit of {limit}",
                AtLeast(extent.segments)
            ),
            Self::TooLarge { term, extent, style } => {
                let largest = largest_dimensions(style);
                write!(
                    formatter,
                    "the diagram of term {term:?} is {} pixels wide and {} pixels high; \
                     the largest diagram of the {style} style is {} pixels wide and {} pixels high",
                    AtLeast(extent.width),
                    extent.height,
                    largest.width,
                    largest.height
                )
            }
            Self::OutOfMemory { term, extent } => write!(
                formatter,
                "the diagram of term {term:?} consists of {} segments, \
                 more than there is memory for",
                AtLeast(extent.segments)
            ),
        }
    }
}

impl std::error::Error for LayoutError {}

#[cfg(test)]
mod tests {
    use lambda_term::{Index, TermStore};

    use super::*;

    #[test]
    fn every_refusal_names_the_term_and_says_what_was_asked_for() {
        let term = TermStore::new().var(Index::ZERO);
        let extent = Extent { width: 11, height: 9, segments: 10 };

        let error = LayoutError::TooManySegments { term, extent, limit: SegmentLimit::segments(9) };
        assert_eq!((error.term(), error.extent()), (term, extent));
        assert_eq!(
            error.to_string(),
            "the diagram of term #1 consists of 10 segments, more than the limit of 9"
        );

        let error = LayoutError::OutOfMemory { term, extent };
        assert_eq!((error.term(), error.extent()), (term, extent));
        assert_eq!(
            error.to_string(),
            "the diagram of term #1 consists of 10 segments, more than there is memory for"
        );

        let extent = Extent { width: 7, height: (1 << 32) - 1, segments: 5 };
        let error = LayoutError::TooLarge { term, extent, style: Style::Alternative };
        assert_eq!((error.term(), error.extent()), (term, extent));
        assert_eq!(
            error.to_string(),
            "the diagram of term #1 is 7 pixels wide and 4294967295 pixels high; the largest \
             diagram of the alternative style is 4294967295 pixels wide and 4294967293 pixels high"
        );
    }

    #[test]
    fn a_saturated_count_is_reported_as_a_lower_bound() {
        let term = TermStore::new().var(Index::ZERO);
        let extent = Extent { width: u64::MAX, height: 401, segments: u64::MAX };
        let error = LayoutError::TooManySegments { term, extent, limit: SegmentLimit::DEFAULT };
        assert_eq!(
            error.to_string(),
            "the diagram of term #1 consists of at least 18446744073709551615 segments, \
             more than the limit of 4194304"
        );
        let error = LayoutError::TooLarge { term, extent, style: Style::Standard };
        assert_eq!(
            error.to_string(),
            "the diagram of term #1 is at least 18446744073709551615 pixels wide and 401 pixels \
             high; the largest diagram of the standard style is 4294967295 pixels wide and \
             4294967295 pixels high"
        );
    }
}
