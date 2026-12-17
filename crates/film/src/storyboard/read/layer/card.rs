//! What a card says: its title, the example its words act out and what
//! each word stands for, its result, and when it replays.

use super::{LayerParts, Reading, once};
use crate::storyboard::error::{StoryboardError, StoryboardErrorKind};
use crate::storyboard::model::{Beats, Outcome, Said, StandsFor};
use crate::storyboard::read::arguments::read_named_colour;
use crate::storyboard::read::{error, unknown_directive};
use crate::storyboard::values::{Arguments, bare, count, quoted};
use crate::storyboard::words::Word;
use crate::time::Seconds;

/// `title "TEXT" at TIME`.
pub(super) fn title(
    reading: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    once(parts.card.title.is_some(), "title", line[0].span)?;
    let text = quoted(arguments.word("the title")?, "the title, quoted")?;
    let (at, _) = reading.at(arguments)?;
    parts.card.title = Some((text.to_owned(), at));
    Ok(())
}

/// `example at TIME spread TIME rise TIME gather TIME white TIME`: each
/// beat at its keyword, none before the one before it.
pub(super) fn example(
    reading: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    once(parts.card.example.is_some(), "example", line[0].span)?;
    let mut times = [Seconds::ZERO; 5];
    let keywords = ["at", "spread", "rise", "gather", "white"];
    let mut latest = Seconds::ZERO;
    for (index, keyword) in keywords.into_iter().enumerate() {
        arguments.expect_keyword(keyword)?;
        let word = arguments.word("a time")?;
        let time = reading.time(word)?;
        if time < latest {
            return Err(error(
                StoryboardErrorKind::OutOfRange {
                    what: "a beat of an example",
                    range: "no earlier than the beat before it",
                    found: word.text.to_string(),
                },
                word.span,
            ));
        }
        latest = time;
        times[index] = time;
    }
    let [appears, spreads, rises, gathers, whitens] = times;
    parts.card.example = Some(Beats { appears, spreads, rises, gathers, whitens });
    Ok(())
}

/// `say "WORDS" function COLOUR` or `say "WORDS" argument N COLOUR`: words
/// of the example, and the part of the term they stand for, each said
/// once.
pub(super) fn say(
    reading: &Reading<'_>,
    _: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    let text = quoted(arguments.word("the words")?, "the words, quoted")?;
    let kind = arguments.word("argument N or function")?;
    let said = |stands_for| parts.card.said.iter().any(|said| said.stands_for == stands_for);
    let stands_for = match bare(kind, "argument N or function")? {
        "function" => {
            once(said(StandsFor::Function), "function", kind.span)?;
            StandsFor::Function
        }
        "argument" => {
            let word = arguments.word("the argument's number, from 1")?;
            let number = argument(word)?;
            once(said(StandsFor::Argument(number)), "argument", word.span)?;
            StandsFor::Argument(number)
        }
        _ => return Err(unknown_directive("say", kind)),
    };
    let colour = read_named_colour(arguments, &reading.storyboard.palette)?;
    parts.card.said.push(Said { text: text.to_owned(), stands_for, colour });
    Ok(())
}

/// The argument `word` numbers, from 1 to 64.
fn argument(word: &Word<'_>) -> Result<u32, StoryboardError> {
    u32::try_from(count(word)?).ok().filter(|&number| (1..=64).contains(&number)).ok_or_else(|| {
        error(
            StoryboardErrorKind::OutOfRange {
                what: "an argument",
                range: "from 1 to 64",
                found: word.text.to_string(),
            },
            word.span,
        )
    })
}

/// `result "TEXT" COLOUR at TIME [unfold TIME] land TIME`: what the term
/// comes to, when it turns to its colour, unfolds into a screen, and
/// lands, each no earlier than the one before.
pub(super) fn result(
    reading: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    once(parts.card.result.is_some(), "result", line[0].span)?;
    let text = quoted(arguments.word("the result")?, "the result, quoted")?;
    let colour = read_named_colour(arguments, &reading.storyboard.palette)?;
    let (turns, _) = reading.at(arguments)?;
    let mut unfolds = None;
    if arguments.keyword("unfold") {
        let word = arguments.word("a time")?;
        let at = no_earlier(
            reading.time(word)?,
            turns,
            word,
            ("when the result unfolds", "once the term has turned to its colour"),
        )?;
        unfolds = Some(at);
        parts.screen = Some(word.span);
    }
    arguments.expect_keyword("land")?;
    let word = arguments.word("a time")?;
    let lands = no_earlier(
        reading.time(word)?,
        unfolds.unwrap_or(turns),
        word,
        ("when the result lands", "once the term has turned to its colour and unfolded"),
    )?;
    let text = text.to_owned();
    parts.card.result = Some(Outcome { text, colour, turns, unfolds, lands });
    Ok(())
}

/// `time`, written `word`, if it is no earlier than `earliest`; `what` it
/// is and the `range` it must be in, for the error if not.
fn no_earlier(
    time: Seconds,
    earliest: Seconds,
    word: &Word<'_>,
    (what, range): (&'static str, &'static str),
) -> Result<Seconds, StoryboardError> {
    if time < earliest {
        return Err(error(
            StoryboardErrorKind::OutOfRange { what, range, found: word.text.to_string() },
            word.span,
        ));
    }
    Ok(time)
}

/// `replay at TIME`: when a card starts to replay what it shows, checked
/// once the layer is read.
pub(super) fn replay(
    reading: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    once(parts.replay.is_some(), "replay", line[0].span)?;
    let (at, word) = reading.at(arguments)?;
    parts.replay = Some((at, word.text.to_string(), word.span));
    Ok(())
}
