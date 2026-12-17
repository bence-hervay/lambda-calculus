//! Reading the values directives take: areas, pairs, beats, steps,
//! colours, places, cells, styles and marks.

use lambda_syntax::Span;

use super::{error, unknown_directive};
use crate::colour::Rgb;
use crate::picture::PictureBox;
use crate::storyboard::error::{StoryboardError, StoryboardErrorKind};
use crate::storyboard::model::{
    BeatPosition, CopyTint, Corner, MarkRule, MarkSpec, Motion, Palette, Place, StepStyle,
    StepsSpec,
};
use crate::storyboard::values::{
    Arguments, bare, colour, count, hue, name, named, percent, quoted, rate, seconds,
};
use crate::storyboard::words::Word;
use crate::time::{Easing, Seconds};

/// What an area of a camera's target is written as.
pub(super) const AREA: &str = "an area such as 10,20,330,200: its left, top, right and bottom";

/// An area of a camera's target, `LEFT,TOP,RIGHT,BOTTOM` in pixels of the
/// picture from the target's top left, its right past its left and its
/// bottom below its top.
pub(super) fn read_area(word: &Word<'_>) -> Result<PictureBox, StoryboardError> {
    let text = bare(word, AREA)?;
    let sides: Vec<f64> = text
        .split(',')
        .map(|side| side.parse::<f64>().ok().filter(|side| side.is_finite()))
        .collect::<Option<_>>()
        .filter(|sides: &Vec<f64>| sides.len() == 4)
        .ok_or_else(|| {
            error(
                StoryboardErrorKind::Expected { expected: AREA, found: word.text.to_string() },
                word.span,
            )
        })?;
    let area = PictureBox { left: sides[0], top: sides[1], right: sides[2], bottom: sides[3] };
    if area.right <= area.left || area.bottom <= area.top {
        return Err(error(
            StoryboardErrorKind::OutOfRange {
                what: "an area",
                range: "its right past its left and its bottom below its top",
                found: word.text.to_string(),
            },
            word.span,
        ));
    }
    Ok(area)
}

/// Two counts with `separator` between them.
pub(super) fn pair(
    word: &Word<'_>,
    separator: char,
    what: &'static str,
) -> Result<(u32, u32), StoryboardError> {
    let text = bare(word, what)?;
    let parts = text.split_once(separator).and_then(|(first, second)| {
        Some((first.parse::<u32>().ok()?, second.parse::<u32>().ok()?))
    });
    parts.ok_or_else(|| {
        error(
            StoryboardErrorKind::Expected { expected: what, found: word.text.to_string() },
            word.span,
        )
    })
}

pub(super) fn read_beat_position(
    arguments: &mut Arguments<'_, '_>,
) -> Result<BeatPosition, StoryboardError> {
    const WHAT: &str = "a count, all, start or end";
    let word = arguments.word(WHAT)?;
    let edge = match &*word.text {
        "all" if !word.quoted => return Ok(BeatPosition::All),
        "start" | "end" if !word.quoted => word.text.to_string(),
        _ => return Ok(BeatPosition::Steps(count(word)?)),
    };
    let component = name(arguments.word("a component")?, "the name of a component")?.to_owned();
    let nth = match arguments.peek() {
        Some(next) if !next.quoted && next.text.starts_with(|c: char| c.is_ascii_digit()) => {
            let word = arguments.word("which application")?;
            let nth = count(word)?;
            u32::try_from(nth).ok().filter(|&nth| nth > 0).ok_or_else(|| {
                error(
                    StoryboardErrorKind::OutOfRange {
                        what: "which application",
                        range: "from 1, the first",
                        found: word.text.to_string(),
                    },
                    word.span,
                )
            })?
        }
        _ => 1,
    };
    Ok(if edge == "start" {
        BeatPosition::Start { component, nth }
    } else {
        BeatPosition::End { component, nth }
    })
}

pub(super) fn read_steps(
    arguments: &mut Arguments<'_, '_>,
    eased: Easing,
) -> Result<StepsSpec, StoryboardError> {
    let kind = arguments.word("each, per-frame, ramp, fill or hold")?;
    Ok(match bare(kind, "each, per-frame, ramp, fill or hold")? {
        "each" => {
            let word = arguments.word("a time")?;
            let interval = seconds(word)?;
            if interval.get() <= 0.0 {
                return Err(error(
                    StoryboardErrorKind::OutOfRange {
                        what: "the time between steps",
                        range: "more than no time",
                        found: word.text.to_string(),
                    },
                    word.span,
                ));
            }
            StepsSpec::Each(interval)
        }
        "per-frame" => StepsSpec::PerFrame(count(arguments.word("a count")?)?),
        "ramp" => {
            let from = rate(arguments.word("the steps a frame at the start")?)?;
            let to = rate(arguments.word("the steps a frame at the end")?)?;
            let easing = arguments.optional_name().unwrap_or(eased);
            StepsSpec::Ramp { from, to, easing }
        }
        "fill" => {
            let easing = arguments.optional_name().unwrap_or(eased);
            let over = if arguments.keyword("over") {
                Some(seconds(arguments.word("a time")?)?)
            } else {
                None
            };
            StepsSpec::Fill { easing, over }
        }
        "hold" => StepsSpec::Hold,
        _ => return Err(unknown_directive("steps", kind)),
    })
}

/// `C,R of CxR`: a cell of a grid, counted from 1.
/// A colour as `#rrggbb`, or a hue by its number or its name in the
/// palette.
pub(super) fn read_colour(word: &Word<'_>, palette: &Palette) -> Result<Rgb, StoryboardError> {
    if word.text.starts_with('#') { colour(word) } else { Ok(Rgb::of_hue(hue(word, palette)?)) }
}

/// A colour as `hue HUE` or `#rrggbb`, the hue by its number or its name
/// in the palette.
pub(super) fn read_named_colour(
    arguments: &mut Arguments<'_, '_>,
    palette: &Palette,
) -> Result<Rgb, StoryboardError> {
    if arguments.keyword("hue") {
        return Ok(Rgb::of_hue(hue(arguments.word("a hue")?, palette)?));
    }
    let word = arguments.word("hue HUE or #rrggbb")?;
    if word.text.starts_with('#') {
        colour(word)
    } else {
        Err(error(
            StoryboardErrorKind::Expected {
                expected: "hue HUE or #rrggbb",
                found: word.text.to_string(),
            },
            word.span,
        ))
    }
}

/// A time longer than none.
pub(super) fn positive(word: &Word<'_>) -> Result<Seconds, StoryboardError> {
    let time = seconds(word)?;
    if time.get() <= 0.0 {
        return Err(error(
            StoryboardErrorKind::OutOfRange {
                what: "a length of time",
                range: "longer than none",
                found: word.text.to_string(),
            },
            word.span,
        ));
    }
    Ok(time)
}

pub(super) fn read_place(arguments: &mut Arguments<'_, '_>) -> Result<Place, StoryboardError> {
    let kind = arguments.word("full, inset or cell")?;
    Ok(match bare(kind, "full, inset or cell")? {
        "full" => Place::Full,
        "inset" => {
            let corner = named::<Corner>(arguments.word("a corner")?)?;
            let part = |word: &Word<'_>, what: &'static str| {
                let fraction = percent(word)?;
                if fraction <= 0.0 {
                    return Err(error(
                        StoryboardErrorKind::OutOfRange {
                            what,
                            range: "more than 0%",
                            found: word.text.to_string(),
                        },
                        word.span,
                    ));
                }
                Ok(fraction)
            };
            let fraction = part(arguments.word("the part of the width")?, "the width of an inset")?;
            let height = if arguments.keyword("by") {
                Some(part(arguments.word("the part of the height")?, "the height of an inset")?)
            } else {
                None
            };
            Place::Inset { corner, fraction, height }
        }
        "cell" => read_cell(arguments)?,
        _ => return Err(unknown_directive("place", kind)),
    })
}

fn read_cell(arguments: &mut Arguments<'_, '_>) -> Result<Place, StoryboardError> {
    const CELL: &str = "a cell such as 2,1";
    const GRID: &str = "a grid such as 4x3";
    let cell = arguments.word(CELL)?;
    let (column, row) = pair(cell, ',', CELL)?;
    if !arguments.keyword("of") {
        return Err(error(StoryboardErrorKind::Missing("of"), cell.span));
    }
    let grid = arguments.word(GRID)?;
    let (columns, rows) = pair(grid, 'x', GRID)?;
    if !(1..=64).contains(&columns) || !(1..=64).contains(&rows) {
        return Err(error(
            StoryboardErrorKind::OutOfRange {
                what: "the sides of a grid",
                range: "from 1 to 64 cells",
                found: grid.text.to_string(),
            },
            grid.span,
        ));
    }
    if !(1..=columns).contains(&column) || !(1..=rows).contains(&row) {
        return Err(error(
            StoryboardErrorKind::OutOfRange {
                what: "a cell",
                range: "within its grid, counted from 1",
                found: cell.text.to_string(),
            },
            cell.span,
        ));
    }
    Ok(Place::Cell { column: column - 1, row: row - 1, columns, rows })
}

pub(super) fn read_style(
    arguments: &mut Arguments<'_, '_>,
    palette: &Palette,
) -> Result<StepStyle, StoryboardError> {
    let kind = arguments.word("move or fade")?;
    Ok(match bare(kind, "move or fade")? {
        "fade" => StepStyle::Fade,
        "move" => {
            let mut motion = Motion::DEFAULT;
            if arguments.keyword("hold") {
                let word = arguments.word("the part of a step it is held")?;
                motion.hold = percent(word)?;
                if motion.hold >= 1.0 {
                    return Err(error(
                        StoryboardErrorKind::OutOfRange {
                            what: "the part of a step it is held",
                            range: "below 100%, to leave room for the morph",
                            found: word.text.to_string(),
                        },
                        word.span,
                    ));
                }
            }
            if arguments.keyword("tint") {
                motion.copies = named::<CopyTint>(arguments.word("mix or keep")?)?;
            }
            let outline = |word: &Word<'_>| !word.quoted && word.text == "outline";
            if arguments.peek().is_some_and(|word| !outline(word)) {
                motion.easing = named::<Easing>(arguments.word("an easing")?)?;
            }
            if arguments.keyword("outline") {
                let what = arguments.word("changing")?;
                if bare(what, "changing")? != "changing" {
                    return Err(unknown_directive("outline", what));
                }
                motion.outline = Some(match arguments.peek() {
                    Some(_) => read_colour(arguments.word("a hue or #rrggbb")?, palette)?,
                    None => Motion::OUTLINE,
                });
            }
            StepStyle::Move(motion)
        }
        _ => return Err(unknown_directive("style", kind)),
    })
}

pub(super) fn read_mark(
    arguments: &mut Arguments<'_, '_>,
    palette: &Palette,
) -> Result<(MarkSpec, Span), StoryboardError> {
    let word = arguments.word("the name of the mark")?;
    let mark_name = name(word, "the name of a mark")?;
    const RULES: &str = "redex, binder, link, argument, contractum, term or current";
    let kind = arguments.word(RULES)?;
    let rule = match bare(kind, RULES)? {
        "current" => MarkRule::Current,
        "redex" => MarkRule::Redex,
        "binder" => MarkRule::Binder,
        "link" => MarkRule::Link,
        "argument" => MarkRule::Argument,
        "contractum" => MarkRule::Contractum,
        "term" => {
            MarkRule::Term(quoted(arguments.word("the term")?, "the term, quoted")?.to_owned())
        }
        _ => return Err(unknown_directive("mark", kind)),
    };
    let colour_hue = if arguments.keyword("hue") {
        hue(arguments.word("a hue")?, palette)?
    } else {
        palette.hue(mark_name).ok_or_else(|| {
            error(
                StoryboardErrorKind::Undefined { what: "hue", name: mark_name.to_owned() },
                word.span,
            )
        })?
    };
    Ok((MarkSpec { name: mark_name.to_owned(), rule, colour: Rgb::of_hue(colour_hue) }, word.span))
}
