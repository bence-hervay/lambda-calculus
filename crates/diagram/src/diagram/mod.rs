//! A diagram as data: its lines, and what each of them stands for.
//!
//! A [`Diagram`] is the size of a picture and the list of its
//! [`Segment`]s. A segment is a line with a [`Role`] and the node it was
//! drawn for. The [`Style`] says which of the two ways of drawing
//! applications the diagram follows. A [`SegmentConsumer`] takes segments
//! one at a time, for whoever does not want the list.
//!
//! Nothing here computes anything: diagrams are made by
//! [`layout`](crate::layout()).

mod consumer;
mod role;
mod segment;
mod style;

use std::fmt;

use lambda_term::Depth;

pub use self::consumer::SegmentConsumer;
pub use self::role::Role;
pub use self::segment::Segment;
pub use self::style::Style;
use crate::geometry::Dimensions;

/// The diagram of one term: the size of its picture and every line in it.
///
/// A diagram is plain data. It is produced by [`layout`](crate::layout()),
/// turned into pixels by [`bitmap`](Self::bitmap) and into vector graphics
/// by [`export::svg`](crate::export::svg).
#[derive(Clone, PartialEq, Eq)]
pub struct Diagram {
    style: Style,
    free_depth: Depth,
    dimensions: Dimensions,
    segments: Vec<Segment>,
}

impl Diagram {
    pub(crate) const fn new(
        style: Style,
        free_depth: Depth,
        dimensions: Dimensions,
        segments: Vec<Segment>,
    ) -> Self {
        Self { style, free_depth, dimensions, segments }
    }

    /// The style the diagram was laid out in.
    #[must_use]
    pub const fn style(&self) -> Style {
        self.style
    }

    /// The number of abstractions above the picture that bind the free
    /// variables of the term and whose lines are not drawn. Zero for a
    /// closed term.
    #[must_use]
    pub const fn free_depth(&self) -> Depth {
        self.free_depth
    }

    /// The size of the picture in pixels. Every segment lies inside it.
    #[must_use]
    pub const fn dimensions(&self) -> Dimensions {
        self.dimensions
    }

    /// The lines of the picture, in the order described for
    /// [`SegmentConsumer`]. No two lines of the same direction overlap, and
    /// none is shorter than two pixels.
    #[must_use]
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// The lines of the picture, without the diagram around them.
    #[must_use]
    pub fn into_segments(self) -> Vec<Segment> {
        self.segments
    }
}

/// The size of the diagram and the number of its segments. The segments
/// themselves, of which there can be millions, are shown by formatting
/// [`segments`](Diagram::segments).
impl fmt::Debug for Diagram {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Diagram")
            .field("style", &self.style)
            .field("free_depth", &self.free_depth.get())
            .field("width", &self.dimensions.width.get())
            .field("height", &self.dimensions.height.get())
            .field("segments", &self.segments.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::{Index, TermStore};

    use crate::layout;

    #[test]
    fn debug_output_counts_the_segments_instead_of_listing_them() {
        let mut store = TermStore::new();
        let variable = store.var(Index::new(1));
        let k = store.abs_many(2, variable);
        let diagram = layout(&store, k).unwrap();
        assert_eq!(
            format!("{diagram:?}"),
            "Diagram { style: Standard, free_depth: 0, width: 3, height: 5, segments: 3 }"
        );
    }
}
