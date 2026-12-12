//! Every format a picture can be written in.

use lambda_term::option::named_option;

use super::raster::RasterFormat;

/// A format the picture of a term can be written in.
///
/// The enum names the formats, for a command line or a file dialogue.
/// [`render`](crate::render()) writes the picture of a term in any of
/// them; a format together with everything it can be told is a
/// [`Rendering`](crate::Rendering).
///
/// | format      | what is written                                   | made from    |
/// |-------------|---------------------------------------------------|--------------|
/// | `pbm`       | a raw portable bitmap (`P4`)                      | a bitmap     |
/// | `plain-pbm` | a plain portable bitmap (`P1`)                    | a bitmap     |
/// | `bmp`       | a Windows bitmap, one bit per pixel               | a bitmap     |
/// | `png`       | a PNG image, one bit per pixel                    | a bitmap     |
/// | `svg`       | scalable vector graphics, a line per segment      | the segments |
/// | `blocks`    | Unicode half blocks, two pixel rows to a line     | a bitmap     |
/// | `ascii`     | underscores and bars, as Tromp's program writes   | a bitmap     |
///
/// ```
/// use lambda_diagram::{PictureFormat, RasterFormat};
///
/// assert_eq!("plain-pbm".parse(), Ok(PictureFormat::PlainPbm));
/// assert_eq!(PictureFormat::PlainPbm.extension(), "pbm");
/// assert_eq!(PictureFormat::PlainPbm.raster(), Some(RasterFormat::PlainPbm));
/// assert_eq!(PictureFormat::Svg.raster(), None);
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PictureFormat {
    /// Raw portable bitmap (`P4`): a line of text and the packed bits.
    Pbm,
    /// Plain portable bitmap (`P1`): the same picture as text.
    PlainPbm,
    /// Windows bitmap, one bit per pixel with a palette of two colours.
    Bmp,
    /// PNG, greyscale with one bit per pixel.
    Png,
    /// Scalable vector graphics: one line for every segment of the diagram.
    Svg,
    /// Unicode half blocks, two pixel rows to a line of text.
    Blocks,
    /// Underscores and bars, the notation of Tromp's own program.
    Ascii,
}

named_option! {
    PictureFormat: "picture format" {
        Pbm => "pbm",
        PlainPbm => "plain-pbm",
        Bmp => "bmp",
        Png => "png",
        Svg => "svg",
        Blocks => "blocks",
        Ascii => "ascii",
    }
}

impl PictureFormat {
    /// The format as one of those that store pixels in a file, or `None`
    /// if it is not one of them.
    #[must_use]
    pub const fn raster(self) -> Option<RasterFormat> {
        match self {
            Self::Pbm => Some(RasterFormat::Pbm),
            Self::PlainPbm => Some(RasterFormat::PlainPbm),
            Self::Bmp => Some(RasterFormat::Bmp),
            Self::Png => Some(RasterFormat::Png),
            Self::Svg | Self::Blocks | Self::Ascii => None,
        }
    }

    /// The customary extension of a file in this format, without the dot.
    /// The two portable bitmaps share `pbm` and the two forms made of
    /// characters share `txt`.
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Pbm | Self::PlainPbm => "pbm",
            Self::Bmp => "bmp",
            Self::Png => "png",
            Self::Svg => "svg",
            Self::Blocks | Self::Ascii => "txt",
        }
    }
}

impl From<RasterFormat> for PictureFormat {
    fn from(format: RasterFormat) -> Self {
        match format {
            RasterFormat::Pbm => Self::Pbm,
            RasterFormat::PlainPbm => Self::PlainPbm,
            RasterFormat::Bmp => Self::Bmp,
            RasterFormat::Png => Self::Png,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_formats_have_names() {
        assert_eq!(PictureFormat::ALL.map(PictureFormat::name), PictureFormat::NAMES);
        assert_eq!(
            PictureFormat::NAMES,
            ["pbm", "plain-pbm", "bmp", "png", "svg", "blocks", "ascii"]
        );
        for format in PictureFormat::ALL {
            assert_eq!(format.to_string(), format.name());
            assert_eq!(format.name().parse(), Ok(format));
        }
        assert_eq!(
            "gif".parse::<PictureFormat>().unwrap_err().to_string(),
            "unknown picture format \"gif\": expected pbm, plain-pbm, bmp, png, svg, blocks or ascii"
        );
        // A name is exact: no other case, no extension, nothing around it.
        for near in ["PNG", ".png", " png", "png ", "", "plain_pbm"] {
            assert!(near.parse::<PictureFormat>().is_err(), "{near:?}");
        }
    }

    #[test]
    fn the_raster_formats_are_picture_formats_of_the_same_names() {
        for raster in RasterFormat::ALL {
            let format = PictureFormat::from(raster);
            assert_eq!(format.name(), raster.name());
            assert_eq!(format.raster(), Some(raster));
        }
        let others: Vec<PictureFormat> =
            PictureFormat::ALL.into_iter().filter(|format| format.raster().is_none()).collect();
        assert_eq!(others, [PictureFormat::Svg, PictureFormat::Blocks, PictureFormat::Ascii]);
        // The raster formats come first and in their own order.
        assert_eq!(PictureFormat::NAMES[..RasterFormat::NAMES.len()], RasterFormat::NAMES);
    }

    #[test]
    fn every_format_has_an_extension_of_letters() {
        let extensions = PictureFormat::ALL.map(PictureFormat::extension);
        assert_eq!(extensions, ["pbm", "pbm", "bmp", "png", "svg", "txt", "txt"]);
        for extension in extensions {
            assert!(extension.bytes().all(|byte| byte.is_ascii_lowercase()), "{extension}");
        }
    }
}
