//! What the one-shot entry point can be told.

use super::framing::Framing;
use super::rounding::Rounding;
use crate::bitmap::PixelLimit;
use crate::diagram::Style;

/// How [`frame_with`](crate::frame_with) draws a term into a frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FrameOptions {
    /// The style of the picture.
    pub style: Style,
    /// The frame and where the picture goes in it.
    pub framing: Framing,
    /// How an exact coverage becomes a grey.
    pub rounding: Rounding,
    /// The largest frame that will be drawn.
    pub limit: PixelLimit,
}

impl FrameOptions {
    /// `framing` in the standard style, with the default rounding and
    /// within the default limit.
    #[must_use]
    pub const fn new(framing: Framing) -> Self {
        Self {
            style: Style::Standard,
            framing,
            rounding: Rounding::Visible,
            limit: PixelLimit::DEFAULT,
        }
    }
}
