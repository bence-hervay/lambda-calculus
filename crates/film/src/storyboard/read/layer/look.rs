//! How a layer looks: its colours, what it stands on, the regions it
//! colours, its tone, the style of its steps, its marks and its captions.

use super::{LayerParts, Reading, once};
use crate::colour::Rgb;
use crate::storyboard::error::{StoryboardError, StoryboardErrorKind};
use crate::storyboard::model::{Caption, CaptionPosition, Ground, RunRegion, Tone};
use crate::storyboard::read::arguments::{read_colour, read_mark, read_style};
use crate::storyboard::read::{error, unknown_directive};
use crate::storyboard::values::{Arguments, bare, colour, hue, named, quoted, time_range};
use crate::storyboard::words::Word;

/// `tint COLOUR`: the colour of what is not marked.
pub(super) fn tint(
    reading: &Reading<'_>,
    _: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    let palette = &reading.storyboard.palette;
    parts.tint = Some(read_colour(arguments.word("a colour or a hue")?, palette)?);
    Ok(())
}

/// `border COLOUR`: the colour of the frame around the layer.
pub(super) fn border(
    reading: &Reading<'_>,
    _: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    let palette = &reading.storyboard.palette;
    parts.border = Some(read_colour(arguments.word("a colour or a hue")?, palette)?);
    Ok(())
}

/// `ground GROUND`: what the layer stands on.
pub(super) fn ground(
    _: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    once(parts.ground.is_some(), "ground", line[0].span)?;
    let ground = named::<Ground>(arguments.word("what the layer stands on")?)?;
    parts.ground = Some((ground, line[0].span));
    Ok(())
}

/// `region REGION COLOUR` or `region REGION hue HUE`: a region of a run's
/// term, coloured once.
pub(super) fn region(
    reading: &Reading<'_>,
    _: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    let word = arguments.word("a region of a run")?;
    let region = named::<RunRegion>(word)?;
    if parts.regions.iter().any(|(other, _)| *other == region) {
        return Err(error(
            StoryboardErrorKind::Duplicate { what: "region", name: region.name().to_owned() },
            word.span,
        ));
    }
    let colour_word = arguments.word("a colour, or hue and a hue")?;
    let colour_of = if colour_word.text == "hue" {
        Rgb::of_hue(hue(arguments.word("a hue")?, &reading.storyboard.palette)?)
    } else {
        colour(colour_word)?
    };
    parts.regions.push((region, colour_of));
    Ok(())
}

/// `tone linear` or `tone gamma POWER`: how the share of a pixel lines
/// light becomes its brightness.
pub(super) fn tone(
    _: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    once(parts.tone.is_some(), "tone", line[0].span)?;
    let kind = arguments.word("linear or gamma")?;
    let tone = match bare(kind, "linear or gamma")? {
        "linear" => Tone::LINEAR,
        "gamma" => gamma(arguments.word("a power")?)?,
        _ => return Err(unknown_directive("tone", kind)),
    };
    parts.tone = Some((tone, line[0].span));
    Ok(())
}

/// The tone of the power `word` says, above 0 and at most 4.
fn gamma(word: &Word<'_>) -> Result<Tone, StoryboardError> {
    let wrong = || {
        error(
            StoryboardErrorKind::Expected {
                expected: "a power above 0, at most 4",
                found: word.text.to_string(),
            },
            word.span,
        )
    };
    let power: f32 = word.text.parse().map_err(|_| wrong())?;
    Tone::gamma(power).ok_or_else(wrong)
}

/// `style ...`: how a step is shown.
pub(super) fn style(
    reading: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    once(parts.style.is_some(), "style", line[0].span)?;
    parts.style = Some(read_style(arguments, &reading.storyboard.palette)?);
    Ok(())
}

/// `mark NAME ...`: a mark, named once.
pub(super) fn mark(
    reading: &Reading<'_>,
    _: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    let (mark, span) = read_mark(arguments, &reading.storyboard.palette)?;
    if parts.marks.iter().any(|other| other.name == mark.name) {
        return Err(error(StoryboardErrorKind::Duplicate { what: "mark", name: mark.name }, span));
    }
    parts.marks.push(mark);
    Ok(())
}

/// `whiten at TIME`: when the regions' colours turn to the plain colour.
pub(super) fn whiten(
    reading: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    once(parts.whitens.is_some(), "whiten", line[0].span)?;
    parts.whitens = Some(reading.at(arguments)?.0);
    Ok(())
}

/// `caption FROM..TO "TEXT" [on REGION | top | bottom]`.
pub(super) fn caption(
    reading: &Reading<'_>,
    _: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    let word = arguments.word("the times of the caption, such as 0.5s..3s")?;
    let (from, to) = time_range(word)?;
    reading.within(word, to)?;
    let text = quoted(arguments.word("the text")?, "the text, quoted")?;
    let on = if arguments.peek().is_some_and(|word| word.text == "on") {
        arguments.word("on")?;
        Some(named::<RunRegion>(arguments.word("the region it is written on")?)?)
    } else {
        None
    };
    let position = match on {
        Some(_) => CaptionPosition::Top,
        None => arguments.optional_name::<CaptionPosition>().unwrap_or(CaptionPosition::Top),
    };
    parts.captions.push(Caption { from, to, text: text.to_owned(), position, on });
    Ok(())
}
