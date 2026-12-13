//! The ways a picture can fail to become a file.

use std::fmt;
use std::io;

use super::format::{RasterFormat, ScaledDimensions};
use crate::geometry::{Dimensions, PictureSize, Scale};

/// A picture that could not be written.
#[derive(Debug)]
pub enum ExportError {
    /// The writer failed, or there was no memory for one row of the
    /// picture.
    Io(io::Error),
    /// The picture has no pixels and the format has no such pictures.
    /// Nothing was written.
    EmptyImage {
        /// The format that was asked for.
        format: RasterFormat,
        /// The size of the picture.
        dimensions: Dimensions,
    },
    /// The picture, enlarged as asked, is larger than the format can say.
    /// Nothing was written.
    TooLargeForFormat {
        /// The format that was asked for.
        format: RasterFormat,
        /// The size of the picture before it is enlarged.
        dimensions: Dimensions,
        /// The factor it was to be enlarged by.
        scale: Scale,
    },
    /// The picture was to be written on a canvas it does not lie wholly
    /// inside. Nothing was written.
    DoesNotFit {
        /// The size of the picture that was to be written.
        picture: PictureSize,
        /// The size of the canvas it was to be written on.
        canvas: PictureSize,
    },
}

impl fmt::Display for ExportError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => error.fmt(formatter),
            Self::EmptyImage { format, dimensions } => write!(
                formatter,
                "a picture of {dimensions} pixels has no pixels, \
                 and a {format} file holds at least one"
            ),
            Self::TooLargeForFormat { format, dimensions, scale } => write!(
                formatter,
                "a picture of {dimensions} pixels at scale {scale} is {} pixels, \
                 and a {format} file holds {}",
                ScaledDimensions::of(*dimensions, *scale),
                format.capacity()
            ),
            Self::DoesNotFit { picture, canvas } => write!(
                formatter,
                "a picture of {picture} pixels does not fit a canvas of {canvas} pixels"
            ),
        }
    }
}

impl std::error::Error for ExportError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::EmptyImage { .. } | Self::TooLargeForFormat { .. } | Self::DoesNotFit { .. } => {
                None
            }
        }
    }
}

impl From<io::Error> for ExportError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use super::*;
    use crate::testing::dimensions;

    #[test]
    fn a_refusal_says_what_was_asked_for_and_what_the_format_holds() {
        let error =
            ExportError::EmptyImage { format: RasterFormat::Png, dimensions: dimensions(0, 5) };
        assert_eq!(
            error.to_string(),
            "a picture of 0 × 5 pixels has no pixels, and a png file holds at least one"
        );
        assert!(error.source().is_none());

        let error = ExportError::TooLargeForFormat {
            format: RasterFormat::Png,
            dimensions: dimensions(3, 2_000_001),
            scale: Scale::new(2048).unwrap(),
        };
        assert_eq!(
            error.to_string(),
            "a picture of 3 × 2000001 pixels at scale 2048 is 6144 × 4096002048 pixels, \
             and a png file holds at most 2147483647 pixels a side"
        );
        let error = ExportError::TooLargeForFormat {
            format: RasterFormat::Bmp,
            dimensions: dimensions(1, i32::MAX as u32),
            scale: Scale::ONE,
        };
        assert_eq!(
            error.to_string(),
            "a picture of 1 × 2147483647 pixels at scale 1 is 1 × 2147483647 pixels, and a bmp \
             file holds at most 2147483647 pixels a side and 4294967295 bytes in all"
        );
    }

    #[test]
    fn a_picture_too_large_for_its_canvas_says_both_sizes() {
        let error = ExportError::DoesNotFit {
            picture: dimensions(11, 9).into(),
            canvas: dimensions(11, 7).into(),
        };
        assert_eq!(
            error.to_string(),
            "a picture of 11 × 9 pixels does not fit a canvas of 11 × 7 pixels"
        );
        assert!(error.source().is_none());
    }

    #[test]
    fn an_input_output_error_keeps_its_message_and_is_the_source() {
        let error = ExportError::from(io::Error::from(io::ErrorKind::StorageFull));
        let inner = io::Error::from(io::ErrorKind::StorageFull).to_string();
        assert_eq!(error.to_string(), inner);
        assert_eq!(error.source().expect("the input/output error").to_string(), inner);
    }
}
