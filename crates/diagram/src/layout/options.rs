//! What the one-shot entry points can be told.

use super::limit::SegmentLimit;
use crate::bitmap::PixelLimit;
use crate::diagram::Style;

/// How [`layout_with`](crate::layout_with) lays a term out.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct LayoutOptions {
    /// The style of the picture.
    pub style: Style,
    /// The largest diagram that will be built.
    pub limit: SegmentLimit,
}

/// How [`draw_with`](crate::draw_with) draws a term.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct DrawOptions {
    /// The style of the picture.
    pub style: Style,
    /// The largest bitmap that will be built.
    pub limit: PixelLimit,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_are_the_standard_style_within_the_default_limits() {
        let layout = LayoutOptions::default();
        assert_eq!((layout.style, layout.limit), (Style::Standard, SegmentLimit::DEFAULT));
        let draw = DrawOptions::default();
        assert_eq!((draw.style, draw.limit), (Style::Standard, PixelLimit::DEFAULT));
    }
}
