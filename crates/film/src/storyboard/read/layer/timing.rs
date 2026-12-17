//! When a layer shows what: the steps of its reduction, its beats and
//! paces, its fade from state to state, and when it appears and leaves.

use super::{LayerParts, Reading};
use crate::storyboard::error::{StoryboardError, StoryboardErrorKind};
use crate::storyboard::model::{Beat, BeatPosition, Fade, Pace};
use crate::storyboard::read::arguments::{positive, read_beat_position, read_steps};
use crate::storyboard::read::{error, unknown_directive};
use crate::storyboard::values::{Arguments, bare, count, name, percent, seconds};
use crate::storyboard::words::Word;
use crate::time::Seconds;

/// `steps ...`: how many steps the layer shows, and how fast.
pub(super) fn steps(
    reading: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    parts.steps = Some((read_steps(arguments, reading.tempo.easing)?, line[0].span));
    Ok(())
}

/// Fails unless the beat at `at`, written `word`, comes after the beat
/// before it.
fn after_the_beat_before(
    parts: &LayerParts,
    word: &Word<'_>,
    at: Seconds,
) -> Result<(), StoryboardError> {
    if parts.beats.last().is_some_and(|beat| beat.at >= at) {
        return Err(error(
            StoryboardErrorKind::OutOfRange {
                what: "the time of a beat",
                range: "after the beat before",
                found: word.text.to_string(),
            },
            word.span,
        ));
    }
    Ok(())
}

/// `beat TIME at POSITION [exp first LENGTH double LENGTH | EASING]`.
pub(super) fn beat(
    reading: &Reading<'_>,
    _: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    let word = arguments.word("the time of the beat")?;
    let at = reading.time(word)?;
    after_the_beat_before(parts, word, at)?;
    arguments.expect_keyword("at")?;
    let position = read_beat_position(arguments)?;
    let pace = if arguments.keyword("exp") {
        arguments.expect_keyword("first")?;
        let first = positive(arguments.word("how long the first step takes")?)?;
        arguments.expect_keyword("double")?;
        let double = positive(arguments.word("the time the rate doubles in")?)?;
        Pace::Exponential { first, double }
    } else {
        Pace::Eased(reading.easing(arguments))
    };
    parts.beats.push(Beat { at, position, pace });
    Ok(())
}

/// `pace end COMPONENT N at TIME first LENGTH ratio R floor LENGTH
/// [EASING]`: a beat at the end of each application of a component from
/// the `N`th, each taking the part `R` of the time of the one before,
/// until one would take less than the floor.
pub(super) fn pace(
    reading: &Reading<'_>,
    _: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    let word = arguments.word("end")?;
    if bare(word, "end")? != "end" {
        return Err(unknown_directive("pace", word));
    }
    let component = name(arguments.word("a component")?, "the name of a component")?.to_owned();
    let nth = application(arguments.word("which application")?)?;
    arguments.expect_keyword("at")?;
    let word = arguments.word("a time")?;
    let mut at = reading.time(word)?;
    after_the_beat_before(parts, word, at)?;
    arguments.expect_keyword("first")?;
    let first = positive(arguments.word("how long the next application takes")?)?;
    arguments.expect_keyword("ratio")?;
    let ratio = ratio(arguments.word("the part one application's time is of the last's")?)?;
    arguments.expect_keyword("floor")?;
    let floor = positive(arguments.word("the shortest time paced")?)?;
    let easing = reading.easing(arguments);
    parts.beats.push(Beat {
        at,
        position: BeatPosition::End { component: component.clone(), nth },
        pace: Pace::Eased(easing),
    });
    let mut length = first.get();
    let mut next = nth;
    while length >= floor.get() {
        next += 1;
        at = reading.within(word, at.plus(Seconds::new(length).expect("a time")))?;
        parts.beats.push(Beat {
            at,
            position: BeatPosition::End { component: component.clone(), nth: next },
            pace: Pace::Eased(easing),
        });
        length *= ratio;
    }
    Ok(())
}

/// Which application `word` names, from 1, the first.
fn application(word: &Word<'_>) -> Result<u32, StoryboardError> {
    u32::try_from(count(word)?).ok().filter(|&nth| nth > 0).ok_or_else(|| {
        error(
            StoryboardErrorKind::OutOfRange {
                what: "which application",
                range: "from 1, the first",
                found: word.text.to_string(),
            },
            word.span,
        )
    })
}

/// The part one application's time is of the last's, as `word` says,
/// above none and below all of it.
fn ratio(word: &Word<'_>) -> Result<f64, StoryboardError> {
    let ratio = percent(word)?;
    if !(ratio > 0.0 && ratio < 1.0) {
        return Err(error(
            StoryboardErrorKind::OutOfRange {
                what: "the part one application's time is of the last's",
                range: "above 0% and below 100%",
                found: word.text.to_string(),
            },
            word.span,
        ));
    }
    Ok(ratio)
}

/// `fade LENGTH [EASING]`: how long a state takes to fade into the next.
pub(super) fn fade(
    reading: &Reading<'_>,
    _: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    let word = arguments.word("the length of the fade")?;
    let length = reading.time(word)?;
    let easing = reading.easing(arguments);
    parts.fade = Fade { length, easing };
    Ok(())
}

/// `appear at TIME [fade LENGTH]`.
pub(super) fn appear(
    reading: &Reading<'_>,
    _: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    parts.appearance.enter = reading.at(arguments)?.0;
    if arguments.keyword("fade") {
        parts.appearance.fade = seconds(arguments.word("a time")?)?;
    }
    Ok(())
}

/// `leave at TIME`.
pub(super) fn leave(
    reading: &Reading<'_>,
    _: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    parts.appearance.leave = Some(reading.at(arguments)?.0);
    Ok(())
}
