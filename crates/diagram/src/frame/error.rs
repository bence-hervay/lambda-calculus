//! The ways a frame can be impossible to draw.

use std::fmt;

use super::framing::Frame;
use crate::bitmap::PixelLimit;
use crate::geometry::{Dimensions, PictureSize, ScaleRatio};

/// A frame that was refused, and what was asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FrameError {
    /// The frame would hold more pixels than the [`PixelLimit`] allows.
    TooManyPixels {
        /// The size that was asked for.
        frame: Dimensions,
        /// The limit that was in force.
        limit: PixelLimit,
    },
    /// The picture at the scale asked for would be wider or higher than
    /// `u32::MAX` pixels, which is as far as coordinates reach.
    TooLarge {
        /// The size of the picture.
        picture: PictureSize,
        /// The scale it was to be drawn at.
        scale: ScaleRatio,
    },
    /// The frame splits pixels more finely than 64-bit counts can follow.
    /// Positions are counted in parts of a pixel: `numerator` of them to a
    /// pixel of the picture and `denominator` to an output pixel, so on
    /// each axis the side of the frame plus one, times the denominator,
    /// and the side of the picture times the numerator plus the origin
    /// times the denominator, must each be at most `u64::MAX`, and so must
    /// the product of the two denominators, which is the area of an output
    /// pixel. Only scales of huge numerators and denominators reach this,
    /// and pictures of a saturated width.
    TooFine {
        /// The size of the picture.
        picture: PictureSize,
        /// The frame it was to be drawn into.
        frame: Frame,
    },
    /// The frame is within the limit that was given but its pixels, or
    /// the counts it is drawn with, could not be allocated.
    OutOfMemory {
        /// The size of the frame.
        frame: Dimensions,
        /// The number of bytes that was asked for.
        bytes: u64,
    },
}

impl fmt::Display for FrameError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TooManyPixels { frame, limit } => write!(
                formatter,
                "a frame of {frame} pixels, {} in all, was asked for, \
                 more than the limit of {limit}",
                frame.pixel_count()
            ),
            Self::TooLarge { picture, scale } => write!(
                formatter,
                "a picture of {picture} pixels at scale {scale} is {} × {} pixels, \
                 and a frame is at most {} pixels a side",
                scale.scaled_length(picture.width),
                scale.scaled_length(picture.height),
                u32::MAX
            ),
            Self::TooFine { picture, frame } => write!(
                formatter,
                "a picture of {picture} pixels at scale {} across and {} down \
                 in a frame of {} pixels splits pixels more finely than 64-bit counts follow",
                frame.horizontal, frame.vertical, frame.dimensions
            ),
            Self::OutOfMemory { frame, bytes } => write!(
                formatter,
                "a frame of {frame} pixels takes {bytes} bytes, more than there is memory for"
            ),
        }
    }
}

impl std::error::Error for FrameError {}

/// Whether positions in `frame` of a picture of `picture` pixels can be
/// counted in 64 bits; see [`FrameError::TooFine`].
pub(super) fn is_countable(picture: PictureSize, frame: Frame) -> bool {
    let axis = |frame_side: u32, picture_side: u64, origin: u32, scale: ScaleRatio| {
        let frame_span = (u64::from(frame_side) + 1).checked_mul(scale.denominator());
        let picture_span = picture_side
            .checked_mul(scale.numerator())
            .zip(u64::from(origin).checked_mul(scale.denominator()))
            .and_then(|(picture, origin)| picture.checked_add(origin));
        frame_span.is_some() && picture_span.is_some()
    };
    let area = frame.horizontal.denominator().checked_mul(frame.vertical.denominator());
    // A saturated width is a lower bound, not a position.
    picture.width < u64::MAX
        && axis(
            frame.dimensions.width.get(),
            picture.width,
            frame.origin.column.get(),
            frame.horizontal,
        )
        && axis(
            frame.dimensions.height.get(),
            picture.height,
            frame.origin.row.get(),
            frame.vertical,
        )
        && area.is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Column, Position, Row};
    use crate::testing::dimensions;

    fn ratio(numerator: u64, denominator: u64) -> ScaleRatio {
        ScaleRatio::new(numerator, denominator).unwrap()
    }

    fn size(width: u64, height: u64) -> PictureSize {
        PictureSize { width, height }
    }

    #[test]
    fn every_refusal_says_what_was_asked_for() {
        let error = FrameError::TooManyPixels {
            frame: dimensions(1920, 1080),
            limit: PixelLimit::pixels(1000),
        };
        assert_eq!(
            error.to_string(),
            "a frame of 1920 × 1080 pixels, 2073600 in all, was asked for, more than the limit of 1000"
        );
        let error = FrameError::TooLarge { picture: size(1 << 31, 5), scale: ratio(3, 1) };
        assert_eq!(
            error.to_string(),
            "a picture of 2147483648 × 5 pixels at scale 3 is 6442450944 × 15 pixels, \
             and a frame is at most 4294967295 pixels a side"
        );
        let frame = Frame {
            dimensions: dimensions(7, 3),
            horizontal: ratio(1, u64::MAX),
            vertical: ScaleRatio::ONE,
            origin: Position::new(Column::new(1), Row::new(0)),
        };
        let error = FrameError::TooFine { picture: size(11, 3), frame };
        assert_eq!(
            error.to_string(),
            "a picture of 11 × 3 pixels at scale 1/18446744073709551615 across and 1 down \
             in a frame of 7 × 3 pixels splits pixels more finely than 64-bit counts follow"
        );
        let error = FrameError::OutOfMemory { frame: dimensions(4, 4), bytes: 160 };
        assert_eq!(
            error.to_string(),
            "a frame of 4 × 4 pixels takes 160 bytes, more than there is memory for"
        );
    }

    #[test]
    fn positions_are_countable_up_to_sixty_four_bits_and_no_further() {
        let frame = |horizontal, vertical, width, height| Frame {
            dimensions: dimensions(width, height),
            horizontal,
            vertical,
            origin: Position::ORIGIN,
        };
        let picture = size(u64::from(u32::MAX), u64::from(u32::MAX));
        let whole = frame(ScaleRatio::ONE, ScaleRatio::ONE, u32::MAX, u32::MAX);
        assert!(is_countable(picture, whole));
        // A frame side of 2³² − 1, plus one, times 2³²: just past 2⁶⁴ − 1.
        let fine = frame(ratio(1, 1 << 32), ScaleRatio::ONE, u32::MAX, 1);
        assert!(!is_countable(size(3, 1), fine));
        let fine_enough = frame(ratio(1, (1 << 32) - 1), ScaleRatio::ONE, u32::MAX, 1);
        assert!(is_countable(size(3, 1), fine_enough));
        // The area of an output pixel overflows although each axis does not.
        let both = frame(ratio(1, 1 << 40), ratio(1, 1 << 30), 3, 3);
        assert!(!is_countable(size(3, 3), both));
        // A numerator that the picture's side overflows.
        let large = frame(ratio(u64::MAX, 1), ScaleRatio::ONE, 3, 3);
        assert!(!is_countable(size(2, 1), large));
        assert!(is_countable(size(1, 1), large));
        // A picture wider than 32 bits count, and one whose width is only
        // known to be at least the largest 64-bit number.
        let one = frame(ScaleRatio::ONE, ScaleRatio::ONE, 3, 3);
        assert!(is_countable(size(u64::MAX - 1, 3), one));
        assert!(!is_countable(size(u64::MAX, 3), one));
    }
}
