//! The formats a picture is written in.

use std::fmt;
use std::path::Path;
use std::str::FromStr;

use lambda_diagram::RasterFormat;
use lambda_term::option::{UnknownName, named_option};

/// The picture formats of `lambda-diagram` that are text and not pixels.
/// The raster formats have an enum there, [`RasterFormat`]; these do not.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TextualFormat {
    /// Scalable vector graphics, drawn from the segments of the diagram.
    Svg,
    /// Unicode half blocks, two pixel rows to a line of text.
    Blocks,
    /// Underscores and bars, as Tromp's own program writes diagrams.
    Ascii,
}

named_option! {
    TextualFormat: "picture format" {
        Svg => "svg",
        Blocks => "blocks",
        Ascii => "ascii",
    }
}

/// A format `lambda-diagram` can write a picture in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PictureFormat {
    /// Pixels: PBM, raw or plain, BMP or PNG.
    Raster(RasterFormat),
    /// Text: SVG, half blocks or ASCII.
    Textual(TextualFormat),
}

/// The number of picture formats.
const COUNT: usize = RasterFormat::NAMES.len() + TextualFormat::NAMES.len();

impl PictureFormat {
    /// Portable network graphics: the format of a picture that is one of
    /// many and goes to a file.
    pub const PNG: Self = Self::Raster(RasterFormat::Png);

    /// Every picture format: the raster formats, then the textual ones.
    pub const ALL: [Self; COUNT] = {
        let mut all = [Self::Raster(RasterFormat::ALL[0]); COUNT];
        let mut position = 0;
        while position < COUNT {
            let raster = RasterFormat::ALL.len();
            all[position] = if position < raster {
                Self::Raster(RasterFormat::ALL[position])
            } else {
                Self::Textual(TextualFormat::ALL[position - raster])
            };
            position += 1;
        }
        all
    };

    /// The name of every picture format, in the order of [`ALL`](Self::ALL):
    /// the names the two enums give themselves.
    pub const NAMES: [&'static str; COUNT] = {
        let mut names = [""; COUNT];
        let mut position = 0;
        while position < COUNT {
            names[position] = Self::ALL[position].name();
            position += 1;
        }
        names
    };

    /// The name of the format.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Raster(format) => format.name(),
            Self::Textual(format) => format.name(),
        }
    }

    /// The extension of a file in this format, without the dot.
    #[must_use]
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Raster(RasterFormat::Pbm | RasterFormat::PlainPbm) => "pbm",
            Self::Raster(RasterFormat::Bmp) => "bmp",
            Self::Raster(RasterFormat::Png) => "png",
            Self::Textual(TextualFormat::Svg) => "svg",
            Self::Textual(TextualFormat::Blocks | TextualFormat::Ascii) => "txt",
        }
    }

    /// The format a file with the name `path` is written in when nothing
    /// else says: the first of [`ALL`](Self::ALL) with the extension of the
    /// name, which for `.pbm` is the raw form and for `.txt` the blocks.
    #[must_use]
    pub fn of_path(path: &Path) -> Option<Self> {
        let extension = path.extension()?.to_str()?;
        Self::ALL.into_iter().find(|format| format.extension().eq_ignore_ascii_case(extension))
    }

    /// Whether a picture in this format is made from the pixels of a
    /// bitmap, which can be a canvas larger than the diagram. Only SVG is
    /// not: it is made from the segments.
    #[must_use]
    pub const fn has_pixels(self) -> bool {
        !matches!(self, Self::Textual(TextualFormat::Svg))
    }

    /// Whether a picture in this format is text a terminal shows, and not
    /// bytes for a viewer.
    #[must_use]
    pub const fn is_plain_text(self) -> bool {
        matches!(self, Self::Textual(TextualFormat::Blocks | TextualFormat::Ascii))
    }
}

/// Writes the [name](Self::name).
impl fmt::Display for PictureFormat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.pad(self.name())
    }
}

/// Reads exactly the [names](Self::NAMES).
impl FromStr for PictureFormat {
    type Err = UnknownName;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        match Self::NAMES.iter().position(|known| *known == name) {
            Some(position) => Ok(Self::ALL[position]),
            None => Err(UnknownName {
                kind: "picture format",
                given: name.to_owned(),
                expected: &Self::NAMES,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn the_formats_are_the_raster_formats_and_then_the_textual_ones() {
        let raster = RasterFormat::ALL.map(PictureFormat::Raster);
        let textual = TextualFormat::ALL.map(PictureFormat::Textual);
        assert_eq!(PictureFormat::ALL[..raster.len()], raster);
        assert_eq!(PictureFormat::ALL[raster.len()..], textual);
        assert_eq!(
            PictureFormat::NAMES,
            ["pbm", "plain-pbm", "bmp", "png", "svg", "blocks", "ascii"]
        );
        let distinct: HashSet<&str> = PictureFormat::NAMES.into_iter().collect();
        assert_eq!(distinct.len(), PictureFormat::NAMES.len(), "no name is used twice");
    }

    #[test]
    fn a_format_prints_and_parses_as_its_name() {
        for format in PictureFormat::ALL {
            assert_eq!(format.to_string(), format.name());
            assert_eq!(format.name().parse(), Ok(format));
        }
        assert_eq!(
            "gif".parse::<PictureFormat>().unwrap_err().to_string(),
            "unknown picture format \"gif\": expected pbm, plain-pbm, bmp, png, svg, blocks or ascii"
        );
    }

    #[test]
    fn a_file_name_says_its_format_by_its_extension() {
        let of = |name: &str| PictureFormat::of_path(Path::new(name));
        assert_eq!(of("two.png"), Some(PictureFormat::Raster(RasterFormat::Png)));
        assert_eq!(of("out/two.PNG"), Some(PictureFormat::Raster(RasterFormat::Png)));
        assert_eq!(of("two.bmp"), Some(PictureFormat::Raster(RasterFormat::Bmp)));
        assert_eq!(of("two.pbm"), Some(PictureFormat::Raster(RasterFormat::Pbm)), "the raw form");
        assert_eq!(of("two.svg"), Some(PictureFormat::Textual(TextualFormat::Svg)));
        assert_eq!(of("two.txt"), Some(PictureFormat::Textual(TextualFormat::Blocks)));
        assert_eq!(of("two.gif"), None);
        assert_eq!(of("two"), None);
        assert_eq!(of("png"), None);
        for format in PictureFormat::ALL {
            let name = format!("picture.{}", format.extension());
            let found = of(&name).expect("every extension is recognised");
            assert_eq!(found.extension(), format.extension());
        }
    }

    #[test]
    fn every_format_but_svg_is_made_of_pixels() {
        for format in PictureFormat::ALL {
            assert_eq!(format.has_pixels(), format.name() != "svg", "{format}");
        }
    }

    #[test]
    fn only_blocks_and_ascii_are_for_a_terminal() {
        let plain: Vec<&str> = PictureFormat::ALL
            .into_iter()
            .filter(|format| format.is_plain_text())
            .map(PictureFormat::name)
            .collect();
        assert_eq!(plain, ["blocks", "ascii"]);
    }
}
