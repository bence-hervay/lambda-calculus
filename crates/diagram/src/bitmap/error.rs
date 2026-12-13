//! The ways a bitmap can be impossible to build or to draw into.

use std::fmt;

use super::limit::PixelLimit;
use crate::geometry::{Dimensions, Position, Scale};

/// A bitmap operation that was refused, and what was asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BitmapError {
    /// The bitmap would hold more pixels than the [`PixelLimit`] allows.
    TooManyPixels {
        /// The size that was asked for.
        dimensions: Dimensions,
        /// The limit that was in force.
        limit: PixelLimit,
    },
    /// Enlarging a bitmap would make it wider or higher than `u32::MAX`
    /// pixels, which is as far as coordinates reach.
    ScaleTooLarge {
        /// The size of the bitmap that was to be enlarged.
        dimensions: Dimensions,
        /// The factors it was to be enlarged by.
        scale: Scale,
    },
    /// A picture was to be drawn into a bitmap it does not lie wholly
    /// inside.
    DoesNotFit {
        /// The size of the picture that was to be drawn.
        picture: Dimensions,
        /// Where its top left corner was to go.
        origin: Position,
        /// The size of the bitmap it was to be drawn into.
        canvas: Dimensions,
    },
    /// The pixels are within the limit that was given but could not be
    /// allocated.
    OutOfMemory {
        /// The size that was asked for.
        dimensions: Dimensions,
        /// The number of bytes that size takes.
        bytes: u64,
    },
}

impl fmt::Display for BitmapError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TooManyPixels { dimensions, limit } => write!(
                formatter,
                "a bitmap of {dimensions} pixels, {} in all, was asked for, \
                 more than the limit of {limit}",
                dimensions.pixel_count()
            ),
            Self::ScaleTooLarge { dimensions, scale } => write!(
                formatter,
                "a bitmap of {dimensions} pixels enlarged at scale {scale} \
                 has a side longer than {} pixels",
                u32::MAX
            ),
            Self::DoesNotFit { picture, origin, canvas } => write!(
                formatter,
                "a picture of {picture} pixels with its corner at {origin} \
                 does not fit a bitmap of {canvas} pixels"
            ),
            Self::OutOfMemory { dimensions, bytes } => write!(
                formatter,
                "a bitmap of {dimensions} pixels takes {bytes} bytes, \
                 more than there is memory for"
            ),
        }
    }
}

impl std::error::Error for BitmapError {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Column, Height, Row, Width};

    #[test]
    fn every_refusal_says_what_was_asked_for() {
        let dimensions = |width, height| Dimensions::new(Width::new(width), Height::new(height));
        let error = BitmapError::DoesNotFit {
            picture: dimensions(11, 9),
            origin: Position::new(Column::new(4), Row::new(2)),
            canvas: dimensions(14, 12),
        };
        assert_eq!(
            error.to_string(),
            "a picture of 11 × 9 pixels with its corner at column 4 of row 2 \
             does not fit a bitmap of 14 × 12 pixels"
        );
        let error = BitmapError::OutOfMemory { dimensions: dimensions(16, 3), bytes: 6 };
        assert_eq!(
            error.to_string(),
            "a bitmap of 16 × 3 pixels takes 6 bytes, more than there is memory for"
        );
    }
}
