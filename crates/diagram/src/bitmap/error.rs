//! The ways a bitmap can be too large to build.

use std::fmt;

use super::scale::Scale;
use crate::geometry::Dimensions;

/// A bitmap that was refused, and the size that was asked for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BitmapError {
    /// The bitmap would hold more pixels than
    /// [`Limits::maximum_pixels`](crate::Limits::maximum_pixels) allows.
    TooManyPixels {
        /// The size that was asked for.
        dimensions: Dimensions,
        /// The limit that was in force.
        limit: u64,
    },
    /// Enlarging a bitmap would make it wider or higher than `u32::MAX`
    /// pixels, which is as far as coordinates reach.
    ScaleTooLarge {
        /// The size of the bitmap that was to be enlarged.
        dimensions: Dimensions,
        /// The factor it was to be enlarged by.
        scale: Scale,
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
                "a bitmap of {dimensions} pixels enlarged {scale} times \
                 has a side longer than {} pixels",
                u32::MAX
            ),
        }
    }
}

impl std::error::Error for BitmapError {}
