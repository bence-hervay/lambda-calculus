//! The result of laying out a term.

use std::fmt;

use lambda_term::Depth;

use crate::bitmap::{Bitmap, BitmapError};
use crate::geometry::{Dimensions, Segment};
use crate::layout::Style;
use crate::limits::Limits;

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

    /// The lines of the picture. No two lines of the same direction overlap,
    /// and none is shorter than two pixels.
    #[must_use]
    pub fn segments(&self) -> &[Segment] {
        &self.segments
    }

    /// The lines of the picture, without the diagram around them.
    #[must_use]
    pub fn into_segments(self) -> Vec<Segment> {
        self.segments
    }

    /// Draws the diagram: a bitmap of the diagram's [`dimensions`] in which
    /// exactly the pixels covered by a segment are lit.
    ///
    /// # Errors
    ///
    /// Fails, before allocating anything, if the picture has more pixels
    /// than `limits` allows.
    ///
    /// [`dimensions`]: Self::dimensions
    pub fn bitmap(&self, limits: &Limits) -> Result<Bitmap, BitmapError> {
        let mut bitmap = Bitmap::new(self.dimensions, limits)?;
        for segment in &self.segments {
            bitmap.draw(segment.line);
        }
        Ok(bitmap)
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

    use crate::layout::{Options, layout};

    #[test]
    fn debug_output_counts_the_segments_instead_of_listing_them() {
        let mut store = TermStore::new();
        let variable = store.var(Index::new(1));
        let k = store.abs_many(2, variable);
        let diagram = layout(&store, k, &Options::default()).unwrap();
        assert_eq!(
            format!("{diagram:?}"),
            "Diagram { style: Standard, free_depth: 0, width: 3, height: 5, segments: 3 }"
        );
    }
}
