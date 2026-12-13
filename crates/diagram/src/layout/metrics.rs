//! What a worker's layouts have cost.

/// How much work a [`Layouter`](crate::Layouter) has done since it was
/// made, in units that do not depend on the machine.
///
/// Every count is exact, so the cost of an operation is the difference
/// between the metrics after it and before it, and the claims the crate
/// makes about its costs are claims about these numbers:
///
/// * [`subterms_measured`](Self::subterms_measured) grows by the number of
///   distinct subterms of a term that the worker had not met before: by
///   nothing when a term is laid out a second time, by no more than the
///   nodes a reduction step created when the next term of a reduction is
///   laid out, and never by anything that depends on the size of the store.
/// * [`nodes_placed`](Self::nodes_placed) grows by the number of nodes of
///   the term as a tree when its segments are produced, and by nothing when
///   the term is refused. It is at most one more than
///   [`segments_emitted`](Self::segments_emitted).
/// * [`bitmap_bytes_written`](Self::bitmap_bytes_written) grows by at most
///   two for every segment drawn plus nine for every eight pixels lit.
/// * [`frame_steps`](Self::frame_steps) grows, for a term drawn into a
///   frame, by a few for every subterm the walk over the graph visits,
///   plus one for every distinct subterm whose references it counts and
///   one for every pixel of the frame: never by anything that depends on
///   the pixels of the full picture, or on the term as a tree.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct LayoutMetrics {
    /// The number of subterms whose position-independent facts were worked
    /// out: one for every distinct node that was new to the worker, once
    /// for laying out and once for drawing into frames.
    pub subterms_measured: u64,
    /// The number of nodes visited while placing segments, counting a
    /// shared node once for every place it occurs in the tree.
    pub nodes_placed: u64,
    /// The number of segments handed to a consumer: collected into a
    /// [`Diagram`](crate::Diagram), drawn into a
    /// [`Bitmap`](crate::Bitmap), or given to a consumer of the caller's.
    pub segments_emitted: u64,
    /// The number of bytes of bitmaps that drawing wrote to: for a
    /// horizontal line every byte it has pixels in, for a vertical line one
    /// byte for each of its pixels.
    pub bitmap_bytes_written: u64,
    /// The steps of drawing into frames: one for every subterm visited,
    /// for every row of a profile worked out or read and for every stem
    /// drawn up from a subterm drawn whole; one for every rectangle of
    /// output pixels added to, at most nine for a line and three times
    /// that for a stem that crosses lines; one for every distinct subterm
    /// whose references are counted; and one for every pixel of every frame
    /// drawn.
    pub frame_steps: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fresh_count_is_zero() {
        assert_eq!(
            LayoutMetrics::default(),
            LayoutMetrics {
                subterms_measured: 0,
                nodes_placed: 0,
                segments_emitted: 0,
                bitmap_bytes_written: 0,
                frame_steps: 0,
            }
        );
    }
}
