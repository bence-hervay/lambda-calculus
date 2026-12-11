//! The ways a term can be too large to draw.

use std::fmt;

use lambda_term::TermId;

/// A term whose diagram was refused, and the size that diagram would have.
///
/// The sizes are computed from the term as a graph, so a refusal is quick
/// even when the diagram would be astronomically large.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LayoutError {
    /// The diagram would consist of more segments than
    /// [`Limits::maximum_segments`](crate::Limits::maximum_segments) allows.
    TooManySegments {
        /// The term that was to be drawn.
        term: TermId,
        /// The number of segments its diagram consists of. Saturates at
        /// `u64::MAX`.
        segments: u64,
        /// The limit that was in force.
        limit: u64,
    },
    /// The diagram would be larger than coordinates can express: wider than
    /// `u32::MAX` pixels, or deeper than [`Depth::MAX`](lambda_term::Depth::MAX)
    /// levels, which is where the standard style reaches `u32::MAX` rows.
    TooLarge {
        /// The term that was to be drawn.
        term: TermId,
        /// The width of its diagram in pixels. Saturates at `u64::MAX`.
        width: u64,
        /// The height of its diagram in pixels.
        height: u64,
    },
}

impl fmt::Display for LayoutError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TooManySegments { term, segments, limit } => write!(
                formatter,
                "the diagram of term {term:?} consists of {segments} segments, \
                 more than the limit of {limit}"
            ),
            Self::TooLarge { term, width, height } => write!(
                formatter,
                "the diagram of term {term:?} is {width} pixels wide and {height} pixels high, \
                 more than coordinates can express"
            ),
        }
    }
}

impl std::error::Error for LayoutError {}
