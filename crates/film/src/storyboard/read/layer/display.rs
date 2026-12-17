//! What becomes of a display a layer shows: averaged into blocks,
//! stretched to its calibration, raised to full contrast, turned to a
//! colour and back, and its newest text lit.

use super::{LayerParts, Reading, once};
use crate::storyboard::error::{StoryboardError, StoryboardErrorKind};
use crate::storyboard::model::{Average, Contrast, Newest, Stretch, Turn};
use crate::storyboard::read::arguments::read_named_colour;
use crate::storyboard::read::error;
use crate::storyboard::values::{Arguments, seconds};
use crate::storyboard::words::Word;

/// `average at TIME over LENGTH [EASING]`.
pub(super) fn average(
    reading: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    once(parts.average.is_some(), "average", line[0].span)?;
    let ((at, _), over) = reading.at_over(arguments)?;
    let easing = reading.easing(arguments);
    parts.average = Some((Average { at, over, easing }, line[0].span));
    Ok(())
}

/// `stretch at TIME over LENGTH [EASING]`.
pub(super) fn stretch(
    reading: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    once(parts.stretch.is_some(), "stretch", line[0].span)?;
    let ((at, _), over) = reading.at_over(arguments)?;
    let easing = reading.easing(arguments);
    parts.stretch = Some((Stretch { at, over, easing }, line[0].span));
    Ok(())
}

/// `contrast at TIME over LENGTH [EASING]`.
pub(super) fn contrast(
    reading: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    once(parts.contrast.is_some(), "contrast", line[0].span)?;
    let ((at, written), over) = reading.at_over(arguments)?;
    let easing = reading.easing(arguments);
    parts.contrast = Some((Contrast { at, over, easing }, line[0].span, written));
    Ok(())
}

/// `turn COLOUR at TIME over LENGTH [back at TIME over LENGTH] [EASING]`,
/// back once it has turned.
pub(super) fn turn(
    reading: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    once(parts.turn.is_some(), "turn", line[0].span)?;
    let colour = read_named_colour(arguments, &reading.storyboard.palette)?;
    let ((at, _), over) = reading.at_over(arguments)?;
    let back = if arguments.keyword("back") {
        let ((back, written), over_back) = reading.at_over(arguments)?;
        if back < at.plus(over) {
            return Err(error(
                StoryboardErrorKind::OutOfRange {
                    what: "when the display turns back",
                    range: "once it has turned",
                    found: back.to_string(),
                },
                written,
            ));
        }
        Some((back, over_back))
    } else {
        None
    };
    let easing = reading.easing(arguments);
    parts.turn = Some((Turn { colour, at, over, back, easing }, line[0].span));
    Ok(())
}

/// `new COLOUR fade LENGTH`: the colour a page's newest text is lit in,
/// and how long it takes to fade.
pub(super) fn new(
    reading: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    once(parts.newest.is_some(), "new", line[0].span)?;
    let colour = read_named_colour(arguments, &reading.storyboard.palette)?;
    arguments.expect_keyword("fade")?;
    let fades = seconds(arguments.word("a time")?)?;
    parts.newest = Some((Newest { colour, fades }, line[0].span));
    Ok(())
}
