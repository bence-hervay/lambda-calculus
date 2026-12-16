//! The ways a frame can be impossible to draw.

use std::fmt;
use std::num::NonZeroU32;

use super::aspect::Aspect;
use super::framing::Frame;
use crate::bitmap::PixelLimit;
use crate::geometry::{Dimensions, Height, PictureSize, ScaleRatio, ScaleRatios};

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
        /// The scales it was to be drawn at.
        scale: ScaleRatios,
    },
    /// The picture, its pixels drawn `aspect` times as high as wide, is
    /// longer on a side than 64 bits count in parts of that proportion: no
    /// scale can be stated for it.
    TooLongInProportion {
        /// The size of the picture.
        picture: PictureSize,
        /// How many times as high as wide a pixel was to be drawn.
        aspect: Aspect,
    },
    /// More bands were asked for than the frame has rows for, one for each
    /// band and the gaps between them.
    TooManyBands {
        /// The bands that were asked for.
        count: NonZeroU32,
        /// The size of the frame.
        frame: Dimensions,
        /// The empty rows between two bands.
        gap: Height,
        /// The most bands the frame holds.
        most: u32,
    },
    /// The frame splits pixels more finely than 64-bit counts can follow.
    /// Positions are counted in parts of a pixel: `numerator` of them to a
    /// pixel of the picture and `denominator` to an output pixel, so on
    /// each axis the side of the frame plus one, times the denominator,
    /// and the side of the picture times the numerator plus the origin
    /// times the denominator, must each be at most `u64::MAX`, and so must
    /// the product of the two denominators, which is the area of an output
    /// pixel. A picture cut into bands counts the width of a band, and the
    /// origin of the last band. Only scales of huge numerators and
    /// denominators reach this, and pictures of a saturated width.
    TooFine {
        /// The size of the picture.
        picture: PictureSize,
        /// The frame it was to be drawn into.
        frame: Frame,
    },
    /// More marks were asked for than a frame keeps counts for.
    TooManyMarks {
        /// The marks that were asked for, each a set of subterms.
        marks: usize,
        /// The most a frame marks.
        most: usize,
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
                scale.horizontal.scaled_length(picture.width),
                scale.vertical.scaled_length(picture.height),
                u32::MAX
            ),
            Self::TooLongInProportion { picture, aspect } => write!(
                formatter,
                "a picture of {picture} pixels, each drawn {aspect} times as high as wide, \
                 is {} × {} parts of that proportion, and 64 bits count at most {}",
                u128::from(picture.width) * u128::from(aspect.wide()),
                u128::from(picture.height) * u128::from(aspect.high()),
                u64::MAX
            ),
            Self::TooManyBands { count, frame, gap, most } => write!(
                formatter,
                "{count} bands were asked for in a frame of {frame} pixels, \
                 and it holds at most {most}: one row each and {} between two",
                gap.get()
            ),
            Self::TooFine { picture, frame } => write!(
                formatter,
                "a picture of {picture} pixels at scale {} across and {} down \
                 in a frame of {} pixels splits pixels more finely than 64-bit counts follow",
                frame.horizontal, frame.vertical, frame.dimensions
            ),
            Self::TooManyMarks { marks, most } => write!(
                formatter,
                "{marks} marks were asked of a frame, and a frame keeps counts for at most {most}"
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
    let axis = |frame_side: u32, picture_side: u64, origin: u64, scale: ScaleRatio| {
        let frame_span = (u64::from(frame_side) + 1).checked_mul(scale.denominator());
        let picture_span = picture_side
            .checked_mul(scale.numerator())
            .zip(origin.checked_mul(scale.denominator()))
            .and_then(|(picture, origin)| picture.checked_add(origin));
        frame_span.is_some() && picture_span.is_some()
    };
    let area = frame.horizontal.denominator().checked_mul(frame.vertical.denominator());
    let bands = frame.bands;
    let last_band = u64::from(bands.count.get() - 1) * u64::from(bands.pitch.get());
    // The picture with its lead, as its positions are counted.
    let (Some(width), Some(height)) = (
        picture.width.checked_add(frame.lead.columns),
        picture.height.checked_add(frame.lead.rows),
    ) else {
        return false;
    };
    // A saturated width is a lower bound, not a position.
    picture.width < u64::MAX
        && width < u64::MAX
        && axis(
            frame.dimensions.width.get(),
            width.min(bands.width.get()),
            u64::from(frame.origin.column.get()),
            frame.horizontal,
        )
        && axis(
            frame.dimensions.height.get(),
            height,
            u64::from(frame.origin.row.get()) + last_band,
            frame.vertical,
        )
        && area.is_some()
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;

    use super::*;
    use crate::frame::{Bands, Lead, Skip};
    use crate::geometry::{Column, Position, Row};
    use crate::testing::dimensions;

    fn ratio(numerator: u64, denominator: u64) -> ScaleRatio {
        ScaleRatio::new(numerator, denominator).unwrap()
    }

    fn size(width: u64, height: u64) -> PictureSize {
        PictureSize { width, height }
    }

    #[test]
    fn a_lead_counts_with_the_picture_and_one_past_64_bits_is_refused() {
        let one = Frame { lead: Lead::NONE, ..Frame::actual(dimensions(3, 3)) };
        let led = |columns, rows| Frame { lead: Lead { columns, rows }, ..one };
        assert!(is_countable(size(10, 3), led(u64::MAX - 11, 0)));
        assert!(!is_countable(size(10, 3), led(u64::MAX - 10, 0)));
        assert!(is_countable(size(10, 3), led(0, u64::MAX - 3)));
        assert!(!is_countable(size(10, 3), led(0, u64::MAX - 2)));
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
        let error = FrameError::TooLarge { picture: size(1 << 31, 5), scale: ratio(3, 1).into() };
        assert_eq!(
            error.to_string(),
            "a picture of 2147483648 × 5 pixels at scale 3 is 6442450944 × 15 pixels, \
             and a frame is at most 4294967295 pixels a side"
        );
        let scale = ScaleRatios { horizontal: ratio(1, 64), vertical: ratio(4, 1) };
        let error = FrameError::TooLarge { picture: size(64, 1 << 31), scale };
        assert_eq!(
            error.to_string(),
            "a picture of 64 × 2147483648 pixels at scale 1/64x4 is 1 × 8589934592 pixels, \
             and a frame is at most 4294967295 pixels a side"
        );
        let aspect = Aspect::new(4, 1).unwrap();
        let error = FrameError::TooLongInProportion { picture: size(3, 1 << 62), aspect };
        assert_eq!(
            error.to_string(),
            "a picture of 3 × 4611686018427387904 pixels, each drawn 4 times as high as wide, \
             is 3 × 18446744073709551616 parts of that proportion, \
             and 64 bits count at most 18446744073709551615"
        );
        let frame = Frame {
            dimensions: dimensions(7, 3),
            horizontal: ratio(1, u64::MAX),
            vertical: ScaleRatio::ONE,
            origin: Position::new(Column::new(1), Row::new(0)),
            bands: Bands::ONE,
            lead: Lead::NONE,
            skip: Skip::NONE,
        };
        let error = FrameError::TooFine { picture: size(11, 3), frame };
        assert_eq!(
            error.to_string(),
            "a picture of 11 × 3 pixels at scale 1/18446744073709551615 across and 1 down \
             in a frame of 7 × 3 pixels splits pixels more finely than 64-bit counts follow"
        );
        let error = FrameError::TooManyBands {
            count: NonZeroU32::new(400).unwrap(),
            frame: dimensions(1920, 1080),
            gap: Height::new(2),
            most: 360,
        };
        assert_eq!(
            error.to_string(),
            "400 bands were asked for in a frame of 1920 × 1080 pixels, \
             and it holds at most 360: one row each and 2 between two"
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
            bands: Bands::ONE,
            lead: Lead::NONE,
            skip: Skip::NONE,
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

    #[test]
    fn a_picture_in_bands_counts_the_width_of_a_band_and_the_origin_of_the_last() {
        let bands = |count: u32, width: u64, pitch: u32| Bands {
            count: NonZeroU32::new(count).unwrap(),
            width: NonZeroU64::new(width).unwrap(),
            pitch: NonZeroU32::new(pitch).unwrap(),
        };
        // 2⁶² cells to a pixel: four pixels of a band reach 2⁶⁴.
        let scale = ratio(1 << 62, 1);
        let frame = |bands| Frame {
            dimensions: dimensions(3, 3),
            horizontal: scale,
            vertical: ScaleRatio::ONE,
            origin: Position::ORIGIN,
            bands,
            lead: Lead::NONE,
            skip: Skip::NONE,
        };
        assert!(!is_countable(size(4, 1), frame(Bands::ONE)));
        assert!(is_countable(size(4, 1), frame(bands(2, 2, 1))));
        assert!(!is_countable(size(4, 1), frame(bands(1, 4, 1))));
        // The last band starts (2³² − 2) · 2³¹ = 2⁶³ − 2³² rows down: with
        // a picture of 2⁶³ + 2³³ rows, past 2⁶⁴ − 1; at half the pitch, not.
        let down = |pitch| Frame {
            dimensions: dimensions(1, 1),
            horizontal: ScaleRatio::ONE,
            vertical: ScaleRatio::ONE,
            origin: Position::ORIGIN,
            bands: bands(u32::MAX - 1, 1, pitch),
            lead: Lead::NONE,
            skip: Skip::NONE,
        };
        let tall = size(1, (1 << 63) + (1 << 33));
        assert!(is_countable(tall, down(1 << 30)));
        assert!(!is_countable(tall, down(1 << 31)));
    }
}
