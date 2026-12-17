//! Reading a camera's directive: when it moves, what it looks at, and how.

use lambda_syntax::Span;

use super::arguments::{AREA, read_area};
use super::{error, unknown_directive};
use crate::picture::PictureBox;
use crate::storyboard::error::{StoryboardError, StoryboardErrorKind};
use crate::storyboard::model::{Fit, RunRegion};
use crate::storyboard::values::{Arguments, bare, factor, name, percent, seconds};
use crate::storyboard::words::Word;
use crate::time::{Easing, Seconds};

/// What a camera directive says, its mark not yet checked.
pub(super) struct CameraWords {
    pub(super) at: Seconds,
    pub(super) target: TargetWords,
    pub(super) area: Option<PictureBox>,
    pub(super) fit: Fit,
    pub(super) margin: f64,
    pub(super) easing: Easing,
    pub(super) over: Seconds,
}

/// `at TIME over TIME`: when something starts, within the shot, with
/// where that is written, and how long it takes; `end` is where the
/// directive ends.
pub(super) fn read_at_over(
    arguments: &mut Arguments<'_, '_>,
    within: &dyn Fn(&Word<'_>, Seconds) -> Result<Seconds, StoryboardError>,
    end: Span,
) -> Result<((Seconds, Span), Seconds), StoryboardError> {
    if !arguments.keyword("at") {
        return Err(error(StoryboardErrorKind::Missing("at"), end));
    }
    let word = arguments.word("a time")?;
    let at = (within(word, seconds(word)?)?, word.span);
    if !arguments.keyword("over") {
        return Err(error(StoryboardErrorKind::Missing("over"), end));
    }
    let over = seconds(arguments.word("a time")?)?;
    Ok((at, over))
}

/// A target with the span of its mark's name.
pub(super) enum TargetWords {
    Whole,
    Regions(Vec<RunRegion>),
    Mark((String, Span)),
    Display,
}

pub(super) fn read_camera(
    arguments: &mut Arguments<'_, '_>,
    within: &dyn Fn(&Word<'_>, Seconds) -> Result<Seconds, StoryboardError>,
    easing: Easing,
) -> Result<CameraWords, StoryboardError> {
    if !arguments.keyword("at") {
        let word = arguments.word("at")?;
        return Err(error(
            StoryboardErrorKind::Expected { expected: "at", found: word.text.to_string() },
            word.span,
        ));
    }
    let word = arguments.word("a time")?;
    let at = within(word, seconds(word)?)?;
    if !arguments.keyword("fit") {
        let word = arguments.word("fit")?;
        return Err(error(
            StoryboardErrorKind::Expected { expected: "fit", found: word.text.to_string() },
            word.span,
        ));
    }
    let kind = arguments.word("whole, mark, regions or display")?;
    let target = match bare(kind, "whole, mark, regions or display")? {
        "whole" => TargetWords::Whole,
        "display" => TargetWords::Display,
        "regions" => {
            // The regions named, joined by commas, if the next word names
            // them.
            let named = arguments.peek().and_then(|word| {
                word.text
                    .split(',')
                    .map(|name| name.parse::<RunRegion>().ok())
                    .collect::<Option<Vec<_>>>()
            });
            if named.is_some() {
                arguments.word("the regions")?;
            }
            TargetWords::Regions(named.unwrap_or_default())
        }
        "mark" => {
            let word = arguments.word("the mark")?;
            TargetWords::Mark((name(word, "the name of a mark")?.to_owned(), word.span))
        }
        _ => return Err(unknown_directive("camera", kind)),
    };
    let mut camera = CameraWords {
        at,
        target,
        area: None,
        fit: Fit::Keep,
        margin: 0.05,
        easing,
        over: Seconds::ZERO,
    };
    while let Some(word) = arguments.peek() {
        if arguments.keyword("area") {
            camera.area = Some(read_area(arguments.word(AREA)?)?);
        } else if arguments.keyword("keep") {
            camera.fit = Fit::Keep;
        } else if arguments.keyword("actual") {
            camera.fit = Fit::Actual;
        } else if arguments.keyword("top") {
            let word = arguments.word("a part")?;
            let part = percent(word)?;
            if part <= 0.0 {
                return Err(error(
                    StoryboardErrorKind::OutOfRange {
                        what: "the part of a target's height",
                        range: "above 0%",
                        found: word.text.to_string(),
                    },
                    word.span,
                ));
            }
            camera.fit = Fit::Top(part);
        } else if arguments.keyword("squeeze") {
            let at_most = match arguments.peek() {
                Some(word) if word.text.ends_with('x') => factor(arguments.word("a factor")?)?,
                _ => f64::INFINITY,
            };
            camera.fit = Fit::Squeeze(at_most);
        } else if arguments.keyword("margin") {
            let word = arguments.word("a part")?;
            let margin = percent(word)?;
            if margin >= 0.5 {
                return Err(error(
                    StoryboardErrorKind::OutOfRange {
                        what: "a margin",
                        range: "below 50%",
                        found: word.text.to_string(),
                    },
                    word.span,
                ));
            }
            camera.margin = margin;
        } else if arguments.keyword("over") {
            camera.over = seconds(arguments.word("a time")?)?;
        } else if let Some(easing) = arguments.optional_name::<Easing>() {
            camera.easing = easing;
        } else {
            return Err(error(StoryboardErrorKind::Unexpected(word.text.to_string()), word.span));
        }
    }
    Ok(camera)
}
