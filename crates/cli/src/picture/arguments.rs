//! The options of a picture, and the rendering they ask for.

use std::path::Path;

use clap::Args;
use lambda_diagram::export::png::Compression;
use lambda_diagram::{PictureFormat, PixelLimit, Polarity, Rendering, Scale, SegmentLimit, Style};

use super::file_name::format_of_path;
use crate::choice::choice;
use crate::error::Error;
use crate::help::{with_default, with_default_among};
use crate::limit::Limit;

/// How a picture is drawn and written: the same options on every
/// subcommand that draws.
///
/// An option that only some formats take has no default here: it is
/// `None` unless it was given, so that giving it for a format that has no
/// use for it can be [refused](Self::rendering).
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

    /// The most pixels a picture may have before it is enlarged, or `unlimited`.
    #[arg(
        long,
        value_name = "PIXELS",
        help = with_default(
            "The most pixels a picture may have before it is enlarged, or `unlimited`",
            Limit::of(PixelLimit::DEFAULT.get())
        )
    )]
    pub pixel_limit: Option<Limit>,

    /// The most line segments an SVG picture may have, or `unlimited`.
    #[arg(
        long,
        value_name = "SEGMENTS",
        help = with_default(
            "The most line segments an SVG picture may have, or `unlimited`",
            Limit::of(SegmentLimit::DEFAULT.get())
        )
    )]
    pub segment_limit: Option<Limit>,
}

/// Reads a scale: a whole number of at least one.
fn parse_scale(text: &str) -> Result<Scale, String> {
    let digits = !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    digits.then(|| text.parse().ok().and_then(Scale::new)).flatten().ok_or_else(|| {
        format!("{text:?} is not a scale: expected a whole number from 1 to {}", u32::MAX)
    })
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
            (None, None) => Ok(PictureFormat::Blocks),
            (None, Some(path)) => format_of_path(path).ok_or_else(|| {
                Error::usage(format!(
                    "the name {} does not say which format to write; add --format",
                    path.display()
                ))
            }),
        }
    }

    /// The rendering of a picture that goes to `output`: its
    /// [format](Self::format_for) with the [options](Self::rendering) that
    /// were given.
    ///
    /// # Errors
    ///
    /// Fails if nothing says which format to write, or if an option was
    /// given that the format has no use for.
    pub fn rendering_for(&self, output: Option<&Path>) -> Result<Rendering, Error> {
        self.rendering(self.format_for(output)?)
    }

    /// The given format with those of these options that were given: what
    /// `lambda-diagram` is asked to make.
    ///
    /// Which format takes which option is not written down here: every
    /// option is offered to the rendering, which takes it or does not.
    ///
    /// # Errors
    ///
    /// Fails if an option was given that the format has no use for: it
    /// would be ignored, and the picture would not be what was asked for.
    pub fn rendering(&self, format: PictureFormat) -> Result<Rendering, Error> {
        let &Self { format: _, style: _, polarity, scale, compression, pixel_limit, segment_limit } =
            self;
        let pixel_limit = pixel_limit.map(|limit| PixelLimit::pixels(limit.get()));
        let segment_limit = segment_limit.map(|limit| SegmentLimit::segments(limit.get()));
        let rendering = Rendering::of(format);
        let rendering = given("--polarity", polarity, rendering, Rendering::with_polarity)?;
        let rendering = given("--scale", scale, rendering, Rendering::with_scale)?;
        let rendering =
            given("--compression", compression, rendering, Rendering::with_compression)?;
        let rendering =
            given("--pixel-limit", pixel_limit, rendering, Rendering::with_pixel_limit)?;
        given("--segment-limit", segment_limit, rendering, Rendering::with_segment_limit)
    }
}

/// `rendering` with the `setting` of `option`, if one was given.
///
/// # Errors
///
/// Fails if a setting was given and the format of the rendering does not
/// take it; the message names the formats that do.
pub(super) fn given<Setting: Copy>(
    option: &str,
    setting: Option<Setting>,
    rendering: Rendering,
    with: impl Fn(Rendering, Setting) -> Option<Rendering>,
) -> Result<Rendering, Error> {
    let Some(setting) = setting else {
        return Ok(rendering);
    };
    with(rendering, setting).ok_or_else(|| {
        let takers: Vec<&str> = PictureFormat::ALL
            .into_iter()
            .filter(|&format| with(Rendering::of(format), setting).is_some())
            .map(PictureFormat::name)
            .collect();
        Error::usage(format!(
            "{option} is not for the format {}: it is for {}",
            rendering.format(),
            takers.join(", ")
        ))
    })
}

#[cfg(test)]
mod tests {
    use lambda_diagram::{BitmapEncoding, ExportOptions};

    use super::*;
    use crate::status::ExitStatus;

    fn arguments() -> PictureArguments {
        PictureArguments {
            format: None,
            style: Style::Standard,
            polarity: None,
            scale: None,
            compression: None,
            pixel_limit: None,
            segment_limit: None,
        }
    }

    /// The names of the formats that `arguments` can be rendered in.
    fn takers(arguments: &PictureArguments) -> Vec<&'static str> {
        PictureFormat::ALL
            .into_iter()
            .filter(|&format| arguments.rendering(format).is_ok())
            .map(PictureFormat::name)
            .collect()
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
        assert_eq!(arguments().format_for(None).unwrap(), PictureFormat::Blocks);
        assert_eq!(arguments().format_for(Some(Path::new("two.png"))).unwrap(), PictureFormat::Png);
        let asked = PictureArguments { format: Some(PictureFormat::Svg), ..arguments() };
        assert_eq!(asked.format_for(Some(Path::new("two.png"))).unwrap(), PictureFormat::Svg);
        assert_eq!(asked.format_for(None).unwrap(), PictureFormat::Svg);
        let error = arguments().format_for(Some(Path::new("two.picture"))).unwrap_err();
        assert_eq!(error.status(), ExitStatus::Usage);
        assert_eq!(
            error.to_string(),
            "the name two.picture does not say which format to write; add --format"
        );
    }

    #[test]
    fn without_options_every_format_is_rendered_with_its_defaults() {
        for format in PictureFormat::ALL {
            assert_eq!(arguments().rendering(format).unwrap(), Rendering::of(format), "{format}");
        }
    }

    #[test]
    fn an_option_is_taken_by_the_formats_that_have_a_use_for_it_and_refused_for_the_others() {
        let coloured = ["pbm", "plain-pbm", "pgm", "plain-pgm", "bmp", "png", "svg"];
        let scale = PictureArguments { scale: Scale::new(4), ..arguments() };
        assert_eq!(takers(&scale), coloured);
        let polarity = PictureArguments { polarity: Some(Polarity::DarkOnLight), ..arguments() };
        assert_eq!(takers(&polarity), coloured);
        let compression = PictureArguments { compression: Some(Compression::Fast), ..arguments() };
        assert_eq!(takers(&compression), ["png"]);
        // A limit that would bound nothing is refused like the others,
        // also when it is the default or no limit at all.
        for limit in [Limit::AtMost(1000), Limit::of(PixelLimit::DEFAULT.get()), Limit::Unlimited] {
            let pixels = PictureArguments { pixel_limit: Some(limit), ..arguments() };
            let bounded = ["pbm", "plain-pbm", "pgm", "plain-pgm", "bmp", "png", "blocks", "ascii"];
            assert_eq!(takers(&pixels), bounded);
            let segments = PictureArguments { segment_limit: Some(limit), ..arguments() };
            assert_eq!(takers(&segments), ["svg"]);
        }
    }

    #[test]
    fn a_refusal_names_the_option_the_format_and_the_formats_the_option_is_for() {
        let message = |arguments: PictureArguments, format| {
            let error = arguments.rendering(format).unwrap_err();
            assert_eq!(error.status(), ExitStatus::Usage);
            error.to_string()
        };
        let scale = PictureArguments { scale: Scale::new(4), ..arguments() };
        assert_eq!(
            message(scale, PictureFormat::Blocks),
            "--scale is not for the format blocks: \
             it is for pbm, plain-pbm, pgm, plain-pgm, bmp, png, svg"
        );
        let compression = PictureArguments { compression: Some(Compression::Fast), ..arguments() };
        assert_eq!(
            message(compression, PictureFormat::Svg),
            "--compression is not for the format svg: it is for png"
        );
        let pixels = PictureArguments { pixel_limit: Some(Limit::AtMost(9)), ..arguments() };
        assert_eq!(
            message(pixels, PictureFormat::Svg),
            "--pixel-limit is not for the format svg: \
             it is for pbm, plain-pbm, pgm, plain-pgm, bmp, png, blocks, ascii"
        );
        let segments = PictureArguments { segment_limit: Some(Limit::Unlimited), ..arguments() };
        assert_eq!(
            message(segments, PictureFormat::Png),
            "--segment-limit is not for the format png: it is for svg"
        );
    }

    #[test]
    fn the_options_given_reach_the_rendering() {
        let given = PictureArguments {
            polarity: Some(Polarity::DarkOnLight),
            scale: Scale::new(8),
            compression: Some(Compression::Fast),
            pixel_limit: Some(Limit::AtMost(1000)),
            ..arguments()
        };
        let export =
            ExportOptions { polarity: Polarity::DarkOnLight, scale: Scale::new(8).unwrap() };
        assert_eq!(
            given.rendering(PictureFormat::Png).unwrap(),
            Rendering::Bitmap {
                encoding: BitmapEncoding::Png { export, compression: Compression::Fast },
                limit: PixelLimit::pixels(1000)
            }
        );
        let svg = PictureArguments {
            compression: None,
            pixel_limit: None,
            segment_limit: Some(Limit::Unlimited),
            ..given
        };
        assert_eq!(
            svg.rendering(PictureFormat::Svg).unwrap(),
            Rendering::Svg { export, limit: SegmentLimit::UNLIMITED }
        );
        let blocks = PictureArguments { pixel_limit: Some(Limit::Unlimited), ..arguments() };
        assert_eq!(
            blocks.rendering(PictureFormat::Blocks).unwrap(),
            Rendering::Bitmap { encoding: BitmapEncoding::Blocks, limit: PixelLimit::UNLIMITED }
        );
    }
}
