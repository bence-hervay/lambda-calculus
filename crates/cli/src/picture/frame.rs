//! The options of a picture drawn into a frame of a chosen size.

use clap::Args;
use lambda_diagram::{
    Dimensions, Framing, Height, PictureFormat, Rendering, Rounding, ScaleRatio, Width,
};

use super::arguments::given;
use crate::choice::choice;
use crate::error::Error;
use crate::help::with_default_among;

/// How a picture is drawn into a frame: its size, or the scale at which
/// the picture is reduced, and how the share of a pixel of the frame that
/// lines cover becomes a grey.
///
/// Like the options of [`PictureArguments`](super::PictureArguments),
/// each is `None` or off unless it was given, and is refused for a format
/// that holds no greys.
#[derive(Args, Clone, Copy, Debug, Default)]
#[command(next_help_heading = "Frame")]
pub struct FrameArguments {
    /// Draw the picture in greys into a frame of this size, its proportions kept
    #[arg(
        long,
        value_name = "WIDTHxHEIGHT",
        value_parser = parse_frame,
        conflicts_with_all = ["scale", "ratio"]
    )]
    pub frame: Option<Dimensions>,

    /// Fill the whole frame, the width and the height each reduced on its own
    #[arg(long, requires = "frame")]
    pub stretch: bool,

    /// Draw the picture in greys at this scale, such as 1/8, into a frame just large enough
    #[arg(long, value_name = "RATIO", value_parser = parse_ratio, conflicts_with = "scale")]
    pub ratio: Option<ScaleRatio>,

    /// How the share of a pixel that lines cover becomes a grey.
    #[arg(
        long,
        value_name = "ROUNDING",
        help = with_default_among(
            "How the share of a pixel that lines cover becomes a grey; `visible` keeps faint lines",
            Rounding::default(),
            Rounding::NAMES
        ),
        hide_possible_values = true,
        value_parser = choice::<Rounding>(Rounding::NAMES)
    )]
    pub rounding: Option<Rounding>,
}

/// Reads the size of a frame: `1920x1080`, both sides at least one.
fn parse_frame(text: &str) -> Result<Dimensions, String> {
    let side = |side: &str| {
        let digits = !side.is_empty() && side.bytes().all(|byte| byte.is_ascii_digit());
        digits.then(|| side.parse::<u32>().ok()).flatten().filter(|&side| side > 0)
    };
    let sides = text.split_once(['x', '×']);
    match sides.and_then(|(width, height)| Some((side(width)?, side(height)?))) {
        Some((width, height)) => Ok(Dimensions::new(Width::new(width), Height::new(height))),
        None => Err(format!(
            "{text:?} is not the size of a frame: expected WIDTHxHEIGHT, such as 1920x1080, \
             each a whole number from 1 to {}",
            u32::MAX
        )),
    }
}

/// Reads a scale: `3`, `1/8` or `3/2`.
fn parse_ratio(text: &str) -> Result<ScaleRatio, String> {
    text.parse().map_err(|_| {
        format!(
            "{text:?} is not a scale: expected a whole number or a fraction such as 1/8, \
             with numbers from 1 to {}",
            u64::MAX
        )
    })
}

impl FrameArguments {
    /// The framing these options ask for, if they ask for one.
    #[must_use]
    pub const fn framing(&self) -> Option<Framing> {
        match (self.frame, self.stretch, self.ratio) {
            (Some(frame), false, _) => Some(Framing::Fit(frame)),
            (Some(frame), true, _) => Some(Framing::Stretch(frame)),
            (None, _, Some(ratio)) => Some(Framing::Scaled(ratio)),
            (None, _, None) => None,
        }
    }

    /// `rendering` drawn into the frame these options ask for, if any,
    /// with its greys rounded as they say.
    ///
    /// # Errors
    ///
    /// Fails if a frame or a rounding is asked of a format that holds no
    /// greys, and a rounding of a PNG image that is not drawn into a
    /// frame.
    pub fn apply(&self, rendering: Rendering) -> Result<Rendering, Error> {
        let option = if self.frame.is_some() { "--frame" } else { "--ratio" };
        let rendering = given(option, self.framing(), rendering, Rendering::with_framing)?;
        let Some(rounding) = self.rounding else {
            return Ok(rendering);
        };
        rendering.with_rounding(rounding).ok_or_else(|| {
            let framed = |format| {
                Rendering::of(format)
                    .with_framing(Framing::Scaled(ScaleRatio::ONE))
                    .is_some_and(|rendering| rendering.with_rounding(rounding).is_some())
            };
            let takers: Vec<&str> = PictureFormat::ALL
                .into_iter()
                .filter(|&format| framed(format))
                .map(PictureFormat::name)
                .collect();
            Error::usage(format!(
                "--rounding is for a picture drawn into a frame, and the format {} is not: \
                 add --frame or --ratio, with a format of {}",
                rendering.format(),
                takers.join(", ")
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::status::ExitStatus;

    fn size(width: u32, height: u32) -> Dimensions {
        Dimensions::new(Width::new(width), Height::new(height))
    }

    #[test]
    fn a_frame_is_two_whole_sides_of_at_least_one() {
        assert_eq!(parse_frame("1920x1080"), Ok(size(1920, 1080)));
        assert_eq!(parse_frame("1×1"), Ok(size(1, 1)));
        assert_eq!(parse_frame("4294967295x7"), Ok(size(u32::MAX, 7)));
        for given in [
            "",
            "1920",
            "x",
            "0x5",
            "5x0",
            "-1x5",
            "1920X1080",
            "1920x1080x3",
            " 9x9",
            "4294967296x1",
        ] {
            let error = parse_frame(given).unwrap_err();
            assert!(error.starts_with(&format!("{given:?} is not the size of a frame")), "{error}");
        }
    }

    #[test]
    fn a_ratio_is_a_whole_number_or_a_fraction() {
        assert_eq!(parse_ratio("3"), Ok(ScaleRatio::new(3, 1).unwrap()));
        assert_eq!(parse_ratio("2/16"), Ok(ScaleRatio::new(1, 8).unwrap()));
        for given in ["", "0", "1/0", "0/3", "1.5", "-1/2", "a/b"] {
            assert!(parse_ratio(given).is_err(), "{given}");
        }
    }

    #[test]
    fn the_options_ask_for_one_framing_or_none() {
        let frame = size(640, 360);
        let half = ScaleRatio::new(1, 2).unwrap();
        let framing = |frame, stretch, ratio| {
            FrameArguments { frame, stretch, ratio, rounding: None }.framing()
        };
        assert_eq!(framing(None, false, None), None);
        assert_eq!(framing(Some(frame), false, None), Some(Framing::Fit(frame)));
        assert_eq!(framing(Some(frame), true, None), Some(Framing::Stretch(frame)));
        assert_eq!(framing(None, false, Some(half)), Some(Framing::Scaled(half)));
    }

    #[test]
    fn a_frame_is_for_the_formats_that_hold_greys() {
        let arguments = FrameArguments { frame: Some(size(64, 48)), ..FrameArguments::default() };
        let png = arguments.apply(Rendering::of(PictureFormat::Png)).unwrap();
        assert_eq!(
            png,
            Rendering::of(PictureFormat::Png).with_framing(Framing::Fit(size(64, 48))).unwrap()
        );
        let error = arguments.apply(Rendering::of(PictureFormat::Svg)).unwrap_err();
        assert_eq!(error.status(), ExitStatus::Usage);
        assert_eq!(
            error.to_string(),
            "--frame is not for the format svg: it is for pgm, plain-pgm, png"
        );
        let ratio = FrameArguments { ratio: ScaleRatio::new(1, 4), ..FrameArguments::default() };
        assert_eq!(
            ratio.apply(Rendering::of(PictureFormat::Bmp)).unwrap_err().to_string(),
            "--ratio is not for the format bmp: it is for pgm, plain-pgm, png"
        );
        // Nothing given changes nothing.
        let unchanged = FrameArguments::default().apply(Rendering::of(PictureFormat::Svg));
        assert_eq!(unchanged.unwrap(), Rendering::of(PictureFormat::Svg));
    }

    #[test]
    fn a_rounding_is_for_a_picture_drawn_into_a_frame() {
        let nearest =
            FrameArguments { rounding: Some(Rounding::Nearest), ..FrameArguments::default() };
        let framed = FrameArguments { frame: Some(size(8, 8)), ..nearest };
        let png = framed.apply(Rendering::of(PictureFormat::Png)).unwrap();
        assert!(matches!(png, Rendering::Greymap { rounding: Rounding::Nearest, .. }), "{png:?}");
        let pgm = nearest.apply(Rendering::of(PictureFormat::Pgm)).unwrap();
        assert!(matches!(pgm, Rendering::Greymap { rounding: Rounding::Nearest, .. }), "{pgm:?}");
        let error = nearest.apply(Rendering::of(PictureFormat::Png)).unwrap_err();
        assert_eq!(error.status(), ExitStatus::Usage);
        assert_eq!(
            error.to_string(),
            "--rounding is for a picture drawn into a frame, and the format png is not: \
             add --frame or --ratio, with a format of pgm, plain-pgm, png"
        );
    }
}
