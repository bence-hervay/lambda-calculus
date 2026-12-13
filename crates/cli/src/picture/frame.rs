//! The options of a picture drawn into a frame of a chosen size.

use std::num::NonZeroU32;

use clap::Args;
use lambda_diagram::{
    Anchor, Aspect, Bands, Dimensions, Frame, Framing, Height, InvalidAspect, PictureFormat,
    Rendering, Rounding, ScaleRatio, ScaleRatios, Width,
};

use super::arguments::given;
use crate::choice::choice;
use crate::error::Error;
use crate::help::{with_default, with_default_among};
use crate::report::{Record, Value};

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

    /// Stack the picture in bands, like lines of text: as many as fill the frame, or COUNT
    #[arg(
        long,
        value_name = "COUNT",
        num_args = 0..=1,
        require_equals = true,
        value_parser = parse_bands,
        requires = "frame",
        conflicts_with = "stretch"
    )]
    pub bands: Option<Option<NonZeroU32>>,

    /// The empty rows of the frame between two bands [default: 2]
    #[arg(long, value_name = "ROWS", requires = "bands")]
    pub band_gap: Option<u32>,

    /// Draw the picture in greys at this scale, such as 1/8 or 1/64x1/4 across and down
    #[arg(long, value_name = "RATIO", value_parser = parse_ratio, conflicts_with = "scale")]
    pub ratio: Option<ScaleRatios>,

    /// Draw a pixel of the picture this many times as high as wide, such as 4 or 1/2
    #[arg(
        long,
        value_name = "ASPECT",
        help = with_default(
            "Draw a pixel of the picture this many times as high as wide, such as 4 or 1/2",
            Aspect::default()
        ),
        value_parser = parse_aspect,
        requires = "frame",
        conflicts_with = "stretch"
    )]
    pub aspect: Option<Aspect>,

    /// Which corner of each picture to hold at the same corner of its frame.
    #[arg(
        long,
        value_name = "ANCHOR",
        help = with_default_among(
            "Hold this corner of each picture at that corner of its frame, or of a run's canvas",
            "centre for diagram; bottom-left for frames, where a diagram has its root",
            Anchor::NAMES
        ),
        hide_possible_values = true,
        value_parser = choice::<Anchor>(Anchor::NAMES)
    )]
    pub anchor: Option<Anchor>,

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

/// The empty rows between two bands unless `--band-gap` says otherwise.
pub const DEFAULT_BAND_GAP: u32 = 2;

/// Reads a number of bands: a whole number of at least one.
fn parse_bands(text: &str) -> Result<NonZeroU32, String> {
    let digits = !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_digit());
    digits.then(|| text.parse().ok()).flatten().ok_or_else(|| {
        format!("{text:?} is not a number of bands: expected a whole number from 1 to {}", u32::MAX)
    })
}

/// `record` with what a report says of `frame`: the scale of the picture
/// in it, one for both axes or one for each, and how many bands and how
/// wide, if the picture is cut into bands.
#[must_use]
pub fn with_frame(record: Record, frame: Frame) -> Record {
    let scale = match frame.horizontal == frame.vertical {
        true => frame.horizontal.to_string(),
        false => format!("{} × {}", frame.horizontal, frame.vertical),
    };
    let record = record.with("scale", Value::text(scale));
    match frame.bands == Bands::ONE {
        true => record,
        false => record
            .with("bands", Value::Count(u64::from(frame.bands.count.get())))
            .with("band_width", Value::Count(frame.bands.width.get())),
    }
}

/// Reads a scale for both axes, `3`, `1/8` or `3/2`, or one for each
/// joined by `x`, across then down: `1/64x1/4`.
fn parse_ratio(text: &str) -> Result<ScaleRatios, String> {
    text.parse().map_err(|_| {
        format!(
            "{text:?} is not a scale: expected a whole number or a fraction such as 1/8, \
             or one for each axis joined by x, across then down, such as 1/64x1/4, \
             with numbers from 1 to {}",
            u64::MAX
        )
    })
}

/// Reads an aspect: `4`, `1/2` or `3/2`.
fn parse_aspect(text: &str) -> Result<Aspect, String> {
    text.parse().map_err(|error: InvalidAspect| error.to_string())
}

impl FrameArguments {
    /// The framing these options ask for, if they ask for one.
    #[must_use]
    pub const fn framing(&self) -> Option<Framing> {
        let gap = match self.band_gap {
            Some(rows) => rows,
            None => DEFAULT_BAND_GAP,
        };
        let framing = match (self.frame, self.stretch, self.bands, self.ratio) {
            (Some(frame), _, Some(count), _) => Framing::bands(frame, count, Height::new(gap)),
            (Some(frame), false, None, _) => Framing::fit(frame),
            (Some(frame), true, None, _) => Framing::stretch(frame),
            (None, _, _, Some(ratio)) => Framing::Scaled(ratio),
            (None, _, _, None) => return None,
        };
        // Only a framing that keeps a proportion takes an aspect.
        let framing = match self.aspect {
            Some(aspect) => match framing.with_aspect(aspect) {
                Some(proportioned) => proportioned,
                None => framing,
            },
            None => framing,
        };
        // A framing that leaves nothing of its frame empty has no anchor.
        match self.anchor {
            Some(anchor) => match framing.with_anchor(anchor) {
                Some(anchored) => Some(anchored),
                None => Some(framing),
            },
            None => Some(framing),
        }
    }

    /// These options with the picture held at `anchor` unless `--anchor`
    /// says otherwise.
    #[must_use]
    pub const fn anchored_by_default(self, anchor: Anchor) -> Self {
        match self.anchor {
            Some(_) => self,
            None => Self { anchor: Some(anchor), ..self },
        }
    }

    /// Refuses `--anchor` where it holds nothing: without a frame of a
    /// given size, and, for a run, without one canvas for every picture,
    /// `same_size` if the command has that option.
    ///
    /// # Errors
    ///
    /// Fails if the anchor was given and holds nothing.
    pub fn check_anchor(&self, same_size: Option<bool>) -> Result<(), Error> {
        if self.anchor.is_none() || self.frame.is_some() {
            return Ok(());
        }
        match same_size {
            None => Err(Error::usage(
                "--anchor places the picture in what it leaves of a frame: add --frame",
            )),
            Some(true) => Ok(()),
            Some(false) => Err(Error::usage(
                "--anchor places the picture in a frame, or every picture of a run on one canvas: \
                 add --frame or --same-size",
            )),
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
                    .with_framing(Framing::scaled(ScaleRatio::ONE))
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
    fn a_ratio_is_a_whole_number_or_a_fraction_for_both_axes_or_one_for_each() {
        let ratio = |numerator, denominator| ScaleRatio::new(numerator, denominator).unwrap();
        assert_eq!(parse_ratio("3"), Ok(ratio(3, 1).into()));
        assert_eq!(parse_ratio("2/16"), Ok(ratio(1, 8).into()));
        assert_eq!(
            parse_ratio("1/64x1/4"),
            Ok(ScaleRatios { horizontal: ratio(1, 64), vertical: ratio(1, 4) })
        );
        for given in
            ["", "0", "1/0", "0/3", "1.5", "-1/2", "a/b", "1/2x", "x1/2", "1/2x0", "1x2x3", "1X2"]
        {
            let error = parse_ratio(given).unwrap_err();
            assert!(error.starts_with(&format!("{given:?} is not a scale")), "{error}");
        }
    }

    #[test]
    fn an_aspect_is_a_whole_number_or_a_fraction_of_32_bit_numbers() {
        assert_eq!(parse_aspect("4"), Ok(Aspect::new(4, 1).unwrap()));
        assert_eq!(parse_aspect("2/4"), Ok(Aspect::new(1, 2).unwrap()));
        for given in ["", "0", "1/0", "4294967296", "1.5", "-4", "4x1"] {
            let error = parse_aspect(given).unwrap_err();
            assert!(error.starts_with(&format!("{given:?} is not an aspect")), "{error}");
        }
    }

    #[test]
    fn a_number_of_bands_is_a_whole_number_of_at_least_one() {
        assert_eq!(parse_bands("1"), Ok(NonZeroU32::MIN));
        assert_eq!(parse_bands("4294967295"), Ok(NonZeroU32::MAX));
        for given in ["", "0", "-1", "2.5", "+3", " 4", "4294967296", "many"] {
            assert_eq!(
                parse_bands(given),
                Err(format!(
                    "{given:?} is not a number of bands: expected a whole number from 1 to \
                     4294967295"
                ))
            );
        }
    }

    #[test]
    fn the_options_ask_for_one_framing_or_none() {
        let frame = size(640, 360);
        let half = ScaleRatio::new(1, 2).unwrap();
        let framing = |frame, stretch, ratio| {
            FrameArguments { frame, stretch, ratio, ..FrameArguments::default() }.framing()
        };
        assert_eq!(framing(None, false, None), None);
        assert_eq!(framing(Some(frame), false, None), Some(Framing::fit(frame)));
        assert_eq!(framing(Some(frame), true, None), Some(Framing::stretch(frame)));
        assert_eq!(framing(None, false, Some(half.into())), Some(Framing::scaled(half)));
        // An aspect for a framing that keeps a proportion.
        let four = Aspect::new(4, 1).unwrap();
        let taller =
            FrameArguments { frame: Some(frame), aspect: Some(four), ..FrameArguments::default() };
        assert_eq!(taller.framing(), Framing::fit(frame).with_aspect(four));
        let bands = FrameArguments { bands: Some(None), ..taller };
        let gap = Height::new(DEFAULT_BAND_GAP);
        assert_eq!(bands.framing(), Framing::bands(frame, None, gap).with_aspect(four));
        let bands = |count, band_gap| {
            let frame = Some(frame);
            FrameArguments { frame, bands: Some(count), band_gap, ..FrameArguments::default() }
                .framing()
        };
        let gap = |rows| Height::new(rows);
        assert_eq!(bands(None, None), Some(Framing::bands(frame, None, gap(DEFAULT_BAND_GAP))));
        let four = NonZeroU32::new(4);
        assert_eq!(bands(four, Some(0)), Some(Framing::bands(frame, four, gap(0))));
    }

    #[test]
    fn a_frame_is_for_the_formats_that_hold_greys() {
        let arguments = FrameArguments { frame: Some(size(64, 48)), ..FrameArguments::default() };
        let png = arguments.apply(Rendering::of(PictureFormat::Png)).unwrap();
        assert_eq!(
            png,
            Rendering::of(PictureFormat::Png).with_framing(Framing::fit(size(64, 48))).unwrap()
        );
        let error = arguments.apply(Rendering::of(PictureFormat::Svg)).unwrap_err();
        assert_eq!(error.status(), ExitStatus::Usage);
        assert_eq!(
            error.to_string(),
            "--frame is not for the format svg: it is for pgm, plain-pgm, png"
        );
        let quarter = ScaleRatio::new(1, 4).map(ScaleRatios::uniform);
        let ratio = FrameArguments { ratio: quarter, ..FrameArguments::default() };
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
