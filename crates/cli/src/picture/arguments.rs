//! The options of a picture, and which of them a format takes.

use std::path::Path;

use clap::Args;
use lambda_diagram::export::png::Compression;
use lambda_diagram::{
    ExportOptions, PixelLimit, Polarity, RasterFormat, Scale, SegmentLimit, Style,
};

use super::format::{PictureFormat, TextualFormat};
use crate::choice::choice;
use crate::error::Error;
use crate::help::{with_default, with_default_among};
use crate::limit::Limit;

/// How a picture is drawn and written: the same options on every
/// subcommand that draws.
#[derive(Args, Clone, Debug)]
#[command(next_help_heading = "Picture")]
pub struct PictureArguments {
    /// The format of the picture
    #[arg(long, value_name = "FORMAT", value_parser = choice::<PictureFormat>(PictureFormat::NAMES))]
    pub format: Option<PictureFormat>,

    /// How applications are drawn
    #[arg(
        long,
        value_name = "STYLE",
        default_value_t = Style::Standard,
        value_parser = choice::<Style>(Style::NAMES)
    )]
    pub style: Style,

    /// Which of black and white the lines are.
    #[arg(
        long,
        value_name = "POLARITY",
        help = with_default_among(
            "Which of black and white the lines are",
            Polarity::default(),
            Polarity::NAMES
        ),
        hide_possible_values = true,
        value_parser = choice::<Polarity>(Polarity::NAMES)
    )]
    pub polarity: Option<Polarity>,

    /// Enlarge the picture: every pixel becomes a square of this many pixels a side.
    #[arg(
        long,
        value_name = "FACTOR",
        help = with_default(
            "Enlarge the picture: every pixel becomes a square of this many pixels a side",
            Scale::default()
        ),
        value_parser = parse_scale
    )]
    pub scale: Option<Scale>,

    /// How hard a PNG file is compressed.
    #[arg(
        long,
        value_name = "EFFORT",
        help = with_default_among(
            "How hard a PNG file is compressed",
            Compression::default(),
            Compression::NAMES
        ),
        hide_possible_values = true,
        value_parser = choice::<Compression>(Compression::NAMES)
    )]
    pub compression: Option<Compression>,

    /// The most pixels a picture may have before it is enlarged, or `unlimited`
    #[arg(long, value_name = "PIXELS", default_value_t = Limit::of(PixelLimit::DEFAULT.get()))]
    pub pixel_limit: Limit,

    /// The most line segments an SVG picture may have, or `unlimited`
    #[arg(long, value_name = "SEGMENTS", default_value_t = Limit::of(SegmentLimit::DEFAULT.get()))]
    pub segment_limit: Limit,
}

/// Reads a scale: a whole number of at least one.
fn parse_scale(text: &str) -> Result<Scale, String> {
    let digits = !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    digits.then(|| text.parse().ok().and_then(Scale::new)).flatten().ok_or_else(|| {
        format!("{text:?} is not a scale: expected a whole number from 1 to {}", u32::MAX)
    })
}

/// A picture format with the options it takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rendering {
    /// A picture made from the pixels of a bitmap.
    Bitmap {
        /// How the bitmap is written.
        file: BitmapFile,
        /// The largest bitmap that is drawn.
        limit: PixelLimit,
    },
    /// Vector graphics, one line per segment of the diagram.
    Svg {
        /// Colours and nominal scale.
        export: ExportOptions,
        /// The largest diagram that is laid out.
        limit: SegmentLimit,
    },
}

/// A way of writing a bitmap.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BitmapFile {
    /// Pixels in a file.
    Raster {
        /// The file format.
        format: RasterFormat,
        /// Colours and scale.
        export: ExportOptions,
        /// How hard the file is compressed; PNG only.
        compression: Compression,
    },
    /// Unicode half blocks, which have neither colours nor a scale.
    Blocks,
    /// Underscores and bars, likewise.
    Ascii,
}

impl PictureArguments {
    /// The format of a picture that goes to `output`: the one asked for,
    /// or else the one the name of the file suggests, or else, on standard
    /// output, half blocks, which a terminal shows.
    ///
    /// # Errors
    ///
    /// Fails if no format is given and the name of the file suggests none.
    pub fn format_for(&self, output: Option<&Path>) -> Result<PictureFormat, Error> {
        match (self.format, output) {
            (Some(format), _) => Ok(format),
            (None, None) => Ok(PictureFormat::Textual(TextualFormat::Blocks)),
            (None, Some(path)) => PictureFormat::of_path(path).ok_or_else(|| {
                Error::usage(format!(
                    "the name {} does not say which format to write; add --format",
                    path.display()
                ))
            }),
        }
    }

    /// The given format with those of these options that it takes.
    ///
    /// # Errors
    ///
    /// Fails if an option is given that the format has no use for: it
    /// would be ignored, and the picture would not be what was asked for.
    pub fn rendering(&self, format: PictureFormat) -> Result<Rendering, Error> {
        let inapplicable = |option: &str, takers: &str| {
            Error::usage(format!("{option} is for {takers}, and the format is {format}"))
        };
        if self.compression.is_some() && format != PictureFormat::Raster(RasterFormat::Png) {
            return Err(inapplicable("--compression", "png"));
        }
        if format.is_plain_text() {
            if self.polarity.is_some() {
                return Err(inapplicable("--polarity", "the formats that have colours"));
            }
            if self.scale.is_some() {
                return Err(inapplicable("--scale", "the formats that have pixels to enlarge"));
            }
        }
        let export = ExportOptions {
            polarity: self.polarity.unwrap_or_default(),
            scale: self.scale.unwrap_or_default(),
        };
        let limit = PixelLimit::pixels(self.pixel_limit.get());
        Ok(match format {
            PictureFormat::Raster(format) => {
                let compression = self.compression.unwrap_or_default();
                Rendering::Bitmap {
                    file: BitmapFile::Raster { format, export, compression },
                    limit,
                }
            }
            PictureFormat::Textual(TextualFormat::Svg) => {
                Rendering::Svg { export, limit: SegmentLimit::segments(self.segment_limit.get()) }
            }
            PictureFormat::Textual(TextualFormat::Blocks) => {
                Rendering::Bitmap { file: BitmapFile::Blocks, limit }
            }
            PictureFormat::Textual(TextualFormat::Ascii) => {
                Rendering::Bitmap { file: BitmapFile::Ascii, limit }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::status::ExitStatus;

    fn arguments() -> PictureArguments {
        PictureArguments {
            format: None,
            style: Style::Standard,
            polarity: None,
            scale: None,
            compression: None,
            pixel_limit: Limit::of(PixelLimit::DEFAULT.get()),
            segment_limit: Limit::of(SegmentLimit::DEFAULT.get()),
        }
    }

    #[test]
    fn a_scale_is_a_whole_number_of_at_least_one() {
        assert_eq!(parse_scale("1"), Ok(Scale::ONE));
        assert_eq!(parse_scale("16").map(Scale::get), Ok(16));
        assert_eq!(parse_scale("4294967295").map(Scale::get), Ok(u32::MAX));
        for given in ["0", "", "-1", "+2", "1.5", "big", "4294967296"] {
            let error = parse_scale(given).unwrap_err();
            assert!(error.contains("is not a scale"), "{given}: {error}");
        }
    }

    #[test]
    fn the_format_is_what_was_asked_for_or_what_the_file_name_says() {
        let png = PictureFormat::Raster(RasterFormat::Png);
        let blocks = PictureFormat::Textual(TextualFormat::Blocks);
        let svg = PictureFormat::Textual(TextualFormat::Svg);
        assert_eq!(arguments().format_for(None).unwrap(), blocks);
        assert_eq!(arguments().format_for(Some(Path::new("two.png"))).unwrap(), png);
        let asked = PictureArguments { format: Some(svg), ..arguments() };
        assert_eq!(asked.format_for(Some(Path::new("two.png"))).unwrap(), svg);
        assert_eq!(asked.format_for(None).unwrap(), svg);
        let error = arguments().format_for(Some(Path::new("two.picture"))).unwrap_err();
        assert_eq!(error.status(), ExitStatus::Usage);
        assert_eq!(
            error.to_string(),
            "the name two.picture does not say which format to write; add --format"
        );
    }

    #[test]
    fn every_format_gets_the_options_it_takes_and_their_defaults() {
        let export = ExportOptions::default();
        let compression = Compression::default();
        let limit = PixelLimit::DEFAULT;
        for format in PictureFormat::ALL {
            let expected = match format {
                PictureFormat::Raster(format) => Rendering::Bitmap {
                    file: BitmapFile::Raster { format, export, compression },
                    limit,
                },
                PictureFormat::Textual(TextualFormat::Svg) => {
                    Rendering::Svg { export, limit: SegmentLimit::DEFAULT }
                }
                PictureFormat::Textual(TextualFormat::Blocks) => {
                    Rendering::Bitmap { file: BitmapFile::Blocks, limit }
                }
                PictureFormat::Textual(TextualFormat::Ascii) => {
                    Rendering::Bitmap { file: BitmapFile::Ascii, limit }
                }
            };
            assert_eq!(arguments().rendering(format).unwrap(), expected, "{format}");
        }
    }

    #[test]
    fn an_option_a_format_cannot_use_is_refused() {
        let scale = PictureArguments { scale: Scale::new(4), ..arguments() };
        let polarity = PictureArguments { polarity: Some(Polarity::DarkOnLight), ..arguments() };
        let compression = PictureArguments { compression: Some(Compression::Fast), ..arguments() };
        for format in PictureFormat::ALL {
            assert_eq!(scale.rendering(format).is_ok(), !format.is_plain_text(), "{format}");
            assert_eq!(polarity.rendering(format).is_ok(), !format.is_plain_text(), "{format}");
            assert_eq!(compression.rendering(format).is_ok(), format.name() == "png", "{format}");
        }
        let blocks = PictureFormat::Textual(TextualFormat::Blocks);
        let error = scale.rendering(blocks).unwrap_err();
        assert_eq!(error.status(), ExitStatus::Usage);
        assert_eq!(
            error.to_string(),
            "--scale is for the formats that have pixels to enlarge, and the format is blocks"
        );
        let error = compression.rendering(blocks).unwrap_err();
        assert_eq!(error.to_string(), "--compression is for png, and the format is blocks");
    }

    #[test]
    fn the_options_given_reach_the_rendering() {
        let given = PictureArguments {
            polarity: Some(Polarity::DarkOnLight),
            scale: Scale::new(8),
            compression: Some(Compression::Fast),
            pixel_limit: Limit::AtMost(1000),
            segment_limit: Limit::Unlimited,
            ..arguments()
        };
        let export =
            ExportOptions { polarity: Polarity::DarkOnLight, scale: Scale::new(8).unwrap() };
        assert_eq!(
            given.rendering(PictureFormat::Raster(RasterFormat::Png)).unwrap(),
            Rendering::Bitmap {
                file: BitmapFile::Raster {
                    format: RasterFormat::Png,
                    export,
                    compression: Compression::Fast
                },
                limit: PixelLimit::pixels(1000)
            }
        );
        let svg = PictureArguments { compression: None, ..given };
        assert_eq!(
            svg.rendering(PictureFormat::Textual(TextualFormat::Svg)).unwrap(),
            Rendering::Svg { export, limit: SegmentLimit::UNLIMITED }
        );
    }
}
