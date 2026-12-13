//! The formats that store pixels, and what each can hold.

use std::fmt;

use lambda_term::option::named_option;

use crate::export::error::ExportError;
use crate::geometry::{Dimensions, Scale};

/// A file format that stores a picture as pixels.
///
/// The enum names the formats and knows what each of them
/// [can hold](Self::check). Writing is done by the module of the format:
/// [`pbm`](crate::export::pbm), [`pgm`](crate::export::pgm),
/// [`bmp`](crate::export::bmp) or [`png`](crate::export::png). PBM and BMP
/// hold a bitmap, PGM a greymap and PNG either. The raster formats are six
/// of the [`PictureFormat`](super::PictureFormat)s, which is the enum to
/// offer a user a choice from.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RasterFormat {
    /// Raw portable bitmap (`P4`): a line of text and the packed bits.
    Pbm,
    /// Plain portable bitmap (`P1`): the same picture as text.
    PlainPbm,
    /// Raw portable greymap (`P5`): a line of text and a byte per pixel.
    Pgm,
    /// Plain portable greymap (`P2`): the same picture as text.
    PlainPgm,
    /// Windows bitmap, one bit per pixel with a palette of two colours.
    Bmp,
    /// PNG, greyscale with one bit or eight bits per pixel.
    Png,
}

/// The size of a picture after it has been enlarged, which can be more than
/// coordinates express.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ScaledDimensions {
    /// The number of pixel columns.
    pub width: u64,
    /// The number of pixel rows.
    pub height: u64,
}

named_option! {
    RasterFormat: "raster format" {
        Pbm => "pbm",
        PlainPbm => "plain-pbm",
        Pgm => "pgm",
        PlainPgm => "plain-pgm",
        Bmp => "bmp",
        Png => "png",
    }
}

impl RasterFormat {
    /// The size a picture of `dimensions` has in a file of this format when
    /// it is written at `scale`, if the format can hold it.
    ///
    /// The writers run this check before they write their first byte. It
    /// only computes: nothing is allocated, whatever the size.
    ///
    /// | format             | holds                                               |
    /// |--------------------|-----------------------------------------------------|
    /// | `pbm`, `plain-pbm` | any picture, including one without pixels           |
    /// | `pgm`, `plain-pgm` | any picture, including one without pixels           |
    /// | `bmp`              | 1 to 2³¹ − 1 pixels a side, in a file under 4 GiB   |
    /// | `png`              | 1 to 2³¹ − 1 pixels a side                          |
    ///
    /// # Errors
    ///
    /// Fails if the format has no pictures without pixels and `dimensions`
    /// has none, or if the enlarged picture is larger than the format can
    /// say.
    pub fn check(
        self,
        dimensions: Dimensions,
        scale: Scale,
    ) -> Result<ScaledDimensions, ExportError> {
        let scaled = ScaledDimensions::of(dimensions, scale);
        let empty = Err(ExportError::EmptyImage { format: self, dimensions });
        let too_large = Err(ExportError::TooLargeForFormat { format: self, dimensions, scale });
        match self {
            Self::Pbm | Self::PlainPbm | Self::Pgm | Self::PlainPgm => Ok(scaled),
            Self::Png => {
                if dimensions.is_empty() {
                    empty
                } else if scaled.width > MAXIMUM_SIDE || scaled.height > MAXIMUM_SIDE {
                    too_large
                } else {
                    Ok(scaled)
                }
            }
            Self::Bmp => {
                if dimensions.is_empty() {
                    empty
                } else if scaled.width > MAXIMUM_SIDE
                    || scaled.height > MAXIMUM_SIDE
                    || bmp_file_size(scaled) > u32::MAX as u64
                {
                    too_large
                } else {
                    Ok(scaled)
                }
            }
        }
    }

    /// What the format can hold, for an error message.
    pub(in crate::export) const fn capacity(self) -> &'static str {
        match self {
            Self::Pbm | Self::PlainPbm | Self::Pgm | Self::PlainPgm => "any number of pixels",
            Self::Bmp => "at most 2147483647 pixels a side and 4294967295 bytes in all",
            Self::Png => "at most 2147483647 pixels a side",
        }
    }
}

/// The longest side PNG and BMP can say: both store a side as a signed
/// 32-bit number.
const MAXIMUM_SIDE: u64 = i32::MAX as u64;

/// The bytes a BMP file has before its pixels: a file header of 14 bytes, an
/// information header of 40 and a palette of two colours of 4 bytes each.
pub(in crate::export) const BMP_HEADER_BYTES: u32 = 14 + 40 + 2 * 4;

/// The number of bytes a row of `width` pixels takes in a BMP file: one bit
/// per pixel, padded to a multiple of four bytes.
pub(in crate::export) const fn bmp_row_bytes(width: u64) -> u64 {
    width.div_ceil(32) * 4
}

/// The size of the BMP file of a picture whose sides are within
/// [`MAXIMUM_SIDE`]. Cannot overflow: under 2²⁸ bytes a row, under 2³¹ rows.
const fn bmp_file_size(scaled: ScaledDimensions) -> u64 {
    BMP_HEADER_BYTES as u64 + bmp_row_bytes(scaled.width) * scaled.height
}

impl ScaledDimensions {
    /// The size of a picture of `dimensions` enlarged `scale` times. Cannot
    /// overflow: all three numbers are below 2³².
    #[must_use]
    pub const fn of(dimensions: Dimensions, scale: Scale) -> Self {
        Self {
            width: dimensions.width.get() as u64 * scale.horizontal() as u64,
            height: dimensions.height.get() as u64 * scale.vertical() as u64,
        }
    }
}

/// Width first, as in `640 × 480`.
impl fmt::Display for ScaledDimensions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} × {}", self.width, self.height)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::dimensions;

    fn scale(factor: u32) -> Scale {
        Scale::new(factor).expect("a nonzero factor")
    }

    fn scaled(width: u64, height: u64) -> ScaledDimensions {
        ScaledDimensions { width, height }
    }

    #[test]
    fn the_formats_have_names() {
        assert_eq!(RasterFormat::ALL.map(RasterFormat::name), RasterFormat::NAMES);
        assert_eq!(RasterFormat::NAMES, ["pbm", "plain-pbm", "pgm", "plain-pgm", "bmp", "png"]);
        assert_eq!("plain-pbm".parse(), Ok(RasterFormat::PlainPbm));
        assert_eq!(
            "jpeg".parse::<RasterFormat>().unwrap_err().to_string(),
            "unknown raster format \"jpeg\": expected pbm, plain-pbm, pgm, plain-pgm, bmp or png"
        );
    }

    #[test]
    fn the_scaled_size_is_both_sides_times_the_scale() {
        let picture = dimensions(11, 9);
        for format in RasterFormat::ALL {
            assert_eq!(format.check(picture, Scale::ONE).unwrap(), scaled(11, 9));
            assert_eq!(format.check(picture, scale(16)).unwrap(), scaled(176, 144));
        }
        assert_eq!(scaled(176, 144).to_string(), "176 × 144");
        let largest = ScaledDimensions::of(dimensions(u32::MAX, u32::MAX), scale(u32::MAX));
        assert_eq!(largest.width, u64::from(u32::MAX) * u64::from(u32::MAX));
    }

    #[test]
    fn a_portable_bitmap_or_greymap_holds_anything() {
        let everything = dimensions(u32::MAX, u32::MAX);
        let portable =
            [RasterFormat::Pbm, RasterFormat::PlainPbm, RasterFormat::Pgm, RasterFormat::PlainPgm];
        for format in portable {
            assert!(format.check(everything, scale(u32::MAX)).is_ok());
            for empty in [dimensions(0, 0), dimensions(0, 7), dimensions(7, 0)] {
                assert!(format.check(empty, scale(3)).is_ok());
            }
        }
    }

    #[test]
    fn png_and_bmp_have_no_pictures_without_pixels() {
        for format in [RasterFormat::Png, RasterFormat::Bmp] {
            for empty in [dimensions(0, 0), dimensions(0, 7), dimensions(7, 0)] {
                let error = format.check(empty, scale(3)).unwrap_err();
                assert!(matches!(error, ExportError::EmptyImage { format: refused, dimensions }
                    if refused == format && dimensions == empty));
            }
        }
    }

    #[test]
    fn a_png_side_ends_at_two_to_the_thirty_first_less_one() {
        let longest = i32::MAX as u32;
        let format = RasterFormat::Png;
        assert!(format.check(dimensions(longest, longest), Scale::ONE).is_ok());
        assert!(format.check(dimensions(1, 1), scale(longest)).is_ok());
        for (picture, factor) in [
            (dimensions(longest + 1, 1), 1),
            (dimensions(1, longest + 1), 1),
            (dimensions(1 << 30, 1), 2),
            (dimensions(1, 3), 1 << 30),
            (dimensions(u32::MAX, u32::MAX), u32::MAX),
        ] {
            let error = format.check(picture, scale(factor)).unwrap_err();
            assert!(
                matches!(error, ExportError::TooLargeForFormat { format: RasterFormat::Png, dimensions, scale: refused }
                    if dimensions == picture && refused == scale(factor)),
                "{picture} at {factor}"
            );
        }
    }

    #[test]
    fn a_bmp_side_ends_like_a_png_side_and_its_file_at_four_gibibytes() {
        let longest = i32::MAX as u32;
        let format = RasterFormat::Bmp;
        // One pixel wide: four bytes a row, 4 GiB of rows is too many.
        assert!(format.check(dimensions(1, longest), Scale::ONE).is_err());
        assert!(format.check(dimensions(longest, 1), Scale::ONE).is_ok());
        assert!(format.check(dimensions(longest + 1, 1), Scale::ONE).is_err());
        // The largest file: 62 bytes of headers and (2^32 − 64) of rows.
        let rows = (1 << 30) - 16;
        assert_eq!(BMP_HEADER_BYTES, 62);
        assert_eq!(bmp_file_size(scaled(32, rows)), (1 << 32) - 2);
        assert!(format.check(dimensions(32, rows as u32), Scale::ONE).is_ok());
        assert!(format.check(dimensions(32, rows as u32 + 1), Scale::ONE).is_err());
        assert!(format.check(dimensions(33, rows as u32), Scale::ONE).is_err());
        // The same picture reached by scaling.
        assert!(format.check(dimensions(16, rows as u32 / 2), scale(2)).is_ok());
        assert!(format.check(dimensions(17, rows as u32 / 2), scale(2)).is_err());
        assert!(format.check(dimensions(u32::MAX, u32::MAX), scale(u32::MAX)).is_err());
    }

    #[test]
    fn bmp_rows_are_padded_to_four_bytes() {
        for (width, bytes) in [(1, 4), (31, 4), (32, 4), (33, 8), (64, 8), (65, 12)] {
            assert_eq!(bmp_row_bytes(width), bytes, "{width} pixels");
        }
    }
}
