//! Where a layer is and how it is looked at: its camera's keys, how it
//! follows and settles, its place on the frame, its moves and its flight
//! onto a region of another layer.

use super::{LayerParts, Reading};
use crate::storyboard::error::{StoryboardError, StoryboardErrorKind};
use crate::storyboard::model::{
    CameraKey, CameraTarget, Flight, LayerIndex, Move, RunRegion, ShotIndex,
};
use crate::storyboard::read::arguments::{positive, read_place};
use crate::storyboard::read::camera::{TargetWords, read_camera};
use crate::storyboard::read::error;
use crate::storyboard::values::{Arguments, bare, named, seconds};
use crate::storyboard::words::Word;

/// `camera at TIME ...`: a key of the camera, no earlier than the one
/// before, on a mark the layer has if it names one.
pub(super) fn camera(
    reading: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    let within = |word: &Word<'_>, time| reading.within(word, time);
    let key = read_camera(arguments, &within, reading.tempo.easing)?;
    if matches!(key.target, TargetWords::Display) {
        parts.display_camera.get_or_insert(line[0].span);
    }
    if let TargetWords::Mark((mark_name, span)) = &key.target
        && !parts.marks.iter().any(|mark| &mark.name == mark_name)
    {
        return Err(error(
            StoryboardErrorKind::Undefined { what: "mark", name: mark_name.clone() },
            *span,
        ));
    }
    if parts.cameras.last().is_some_and(|last| last.at > key.at) {
        return Err(error(
            StoryboardErrorKind::OutOfRange {
                what: "the time of a camera",
                range: "no earlier than the camera before",
                found: line[2].text.to_string(),
            },
            line[2].span,
        ));
    }
    parts.cameras.push(CameraKey {
        at: key.at,
        target: match key.target {
            TargetWords::Whole => CameraTarget::Whole,
            TargetWords::Regions(regions) => CameraTarget::Regions(regions),
            TargetWords::Mark((mark_name, _)) => CameraTarget::Mark(mark_name),
            TargetWords::Display => CameraTarget::Display,
        },
        area: key.area,
        fit: key.fit,
        margin: key.margin,
        easing: key.easing,
        over: key.over,
    });
    Ok(())
}

/// `follow TIME`: how slowly a camera follows what it looks at.
pub(super) fn follow(
    _: &Reading<'_>,
    _: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    parts.follow = seconds(arguments.word("a time")?)?;
    Ok(())
}

/// `settle TIME`: the time around a frame whose sizes a camera fits.
pub(super) fn settle(
    _: &Reading<'_>,
    _: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    let word = arguments.word("a time")?;
    parts.settle = Some((seconds(word)?, word.span));
    Ok(())
}

/// `place PLACE`: where on the frame the layer is.
pub(super) fn place(
    _: &Reading<'_>,
    _: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    parts.place = read_place(arguments)?;
    Ok(())
}

/// `move at TIME [over LENGTH] to PLACE`, after the move before.
pub(super) fn move_to(
    reading: &Reading<'_>,
    _: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    let (at, word) = reading.at(arguments)?;
    if parts.moves.last().is_some_and(|other| other.at >= at) {
        return Err(error(
            StoryboardErrorKind::OutOfRange {
                what: "the time of a move",
                range: "after the move before",
                found: word.text.to_string(),
            },
            word.span,
        ));
    }
    let over = if arguments.keyword("over") {
        positive(arguments.word("a time")?)?
    } else {
        reading.tempo.long
    };
    arguments.expect_keyword("to")?;
    let to = read_place(arguments)?;
    parts.moves.push(Move { at, over, to });
    Ok(())
}

/// `fly at TIME over LENGTH to SHOT/NAME REGION [EASING]`: onto a region
/// an earlier layer of the same shot colours.
pub(super) fn fly(
    reading: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    super::once(parts.fly.is_some(), "fly", line[0].span)?;
    let (at, _) = reading.at(arguments)?;
    arguments.expect_keyword("over")?;
    let over = seconds(arguments.word("a time")?)?;
    arguments.expect_keyword("to")?;
    let word = arguments.word("the layer that shows the region, as shot/name")?;
    let other = bare(word, "a layer, as shot/name")?;
    // An earlier layer of the same shot, drawn first in a frame.
    let layers = &reading.storyboard.layers;
    let to = layers
        .iter()
        .position(|layer| layer.name == other && layer.shot == ShotIndex(reading.shot))
        .ok_or_else(|| {
            error(
                StoryboardErrorKind::Undefined {
                    what: "layer earlier in the shot",
                    name: other.to_owned(),
                },
                word.span,
            )
        })?;
    let word = arguments.word("a region of a run")?;
    let region = named::<RunRegion>(word)?;
    if !layers[to].regions.iter().any(|&(coloured, _)| coloured == region) {
        return Err(error(
            StoryboardErrorKind::Unexpected(format!(
                "fly: {other} does not colour the region {region}"
            )),
            word.span,
        ));
    }
    let easing = reading.easing(arguments);
    let flight = Flight { at, over, to: LayerIndex(to), region, easing };
    parts.fly = Some((flight, line[0].span));
    Ok(())
}
