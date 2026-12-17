//! Reading a storyboard: entries, then the directives of each.

mod arguments;
mod camera;
mod layer;
mod run;

use lambda_syntax::Span;
use lambda_syntax::entries::{Entry, entries};

use super::error::{StoryboardError, StoryboardErrorKind};
use super::model::{Corner, Counter, FadeOut, Film, Palette, Shot, ShotCounter, Storyboard, Tempo};
use super::values::{
    Arguments, MOST_TEXT_SCALE, bare, colour, count, frame_rate, frame_size, hue, name, named,
    seconds,
};
use super::words::{Word, lines, words};
use crate::colour::Rgb;
use crate::time::Easing;

use self::arguments::positive;
use self::layer::read_layer;
use self::run::read_run;

/// The lines of an entry after its head, each as its words and the empty
/// span at its end; blank lines and comments left out.
fn directives<'source>(
    entry: &Entry<'source>,
) -> Result<Vec<(Vec<Word<'source>>, Span)>, StoryboardError> {
    let body = entry.body();
    let mut found = Vec::new();
    if body.text.is_empty() {
        return Ok(found);
    }
    for (line, offset) in lines(body.text, body.offset) {
        let line_words = words(line, offset)?;
        if !line_words.is_empty() {
            let end = Span::empty(offset.saturating_add(u32::try_from(line.len()).unwrap_or(0)));
            found.push((line_words, end));
        }
    }
    Ok(found)
}

fn error(kind: StoryboardErrorKind, span: Span) -> StoryboardError {
    StoryboardError::new(kind, span)
}

fn unknown_directive(entry: &'static str, word: &Word<'_>) -> StoryboardError {
    error(StoryboardErrorKind::UnknownDirective { entry, found: word.text.to_string() }, word.span)
}

/// Reads a storyboard.
///
/// # Errors
///
/// Fails at the first thing wrong, with its place: lines not laid out as
/// entries, an unknown entry or directive, a value that is not what its
/// place wants or out of its range, a name undefined or given twice, no
/// film entry first, no shot.
pub fn read(source: &str) -> Result<Storyboard, StoryboardError> {
    let entries = entries(source)
        .map_err(|problem| error(StoryboardErrorKind::Layout(problem), problem.span))?;
    let mut entries = entries.iter();
    let first = entries.next().ok_or_else(|| error(StoryboardErrorKind::NoFilm, Span::empty(0)))?;
    let film = read_film(first)?;
    let mut storyboard = Storyboard {
        film,
        palette: Palette::default(),
        shots: Vec::new(),
        layers: Vec::new(),
        runs: Vec::new(),
    };
    for entry in entries {
        let head = entry.head();
        let head_words = words(head.text, head.offset)?;
        let kind = head_words.first().expect("an entry's head has a word");
        let end = head.without_comment().trimmed_end().end();
        let mut arguments = Arguments::new(&head_words[1..], end);
        match &*kind.text {
            "palette" => {
                arguments.finish()?;
                read_palette(entry, &mut storyboard.palette)?;
            }
            "shot" => {
                let shot = read_shot(entry, &mut arguments, &storyboard)?;
                storyboard.shots.push(shot);
            }
            "layer" => {
                let layer = read_layer(entry, &mut arguments, &storyboard)?;
                storyboard.layers.push(layer);
            }
            "run" => {
                let run = read_run(entry, &mut arguments, &storyboard)?;
                storyboard.runs.push(run);
            }
            "film" => {
                return Err(error(StoryboardErrorKind::Repeated("the film entry"), kind.span));
            }
            other => {
                return Err(error(StoryboardErrorKind::UnknownEntry(other.to_owned()), kind.span));
            }
        }
    }
    if storyboard.shots.is_empty() {
        return Err(error(
            StoryboardErrorKind::NoShots,
            Span::empty(source.len().try_into().unwrap_or(0)),
        ));
    }
    Ok(storyboard)
}

fn read_film(entry: &Entry<'_>) -> Result<Film, StoryboardError> {
    let head = entry.head();
    let head_words = words(head.text, head.offset)?;
    let kind = head_words.first().expect("an entry's head has a word");
    if kind.quoted || kind.text != "film" {
        return Err(error(StoryboardErrorKind::NoFilm, kind.span));
    }
    let mut arguments =
        Arguments::new(&head_words[1..], head.without_comment().trimmed_end().end());
    let size = frame_size(arguments.word("the size of a frame")?)?;
    let rate = frame_rate(arguments.word("the frame rate")?)?;
    arguments.finish()?;
    let mut film = Film {
        size,
        rate,
        background: Rgb::from_srgb8(6, 6, 10),
        plain: Rgb::grey(0.62),
        text_scale: 3,
        border_width: 2,
        counter: None,
        tempo: Tempo::DEFAULT,
    };
    // The counter's scale, if it gives one: the font's otherwise, wherever
    // the font is given.
    let mut counter_scale = None;
    for (line, end) in directives(entry)? {
        let mut arguments = Arguments::new(&line[1..], end);
        match &*line[0].text {
            "background" => film.background = colour(arguments.word("a colour")?)?,
            "plain" => film.plain = colour(arguments.word("a colour")?)?,
            "font" => {
                let font = arguments.word("a font")?;
                if bare(font, "a font")? != "unscii-8" {
                    return Err(error(
                        StoryboardErrorKind::Expected {
                            expected: "unscii-8, the one font there is",
                            found: font.text.to_string(),
                        },
                        font.span,
                    ));
                }
                if arguments.keyword("scale") {
                    film.text_scale =
                        text_scale(arguments.word("a scale")?, "the scale of the font")?;
                }
            }
            "tempo" => {
                let easing = named::<Easing>(arguments.word("an easing")?)?;
                let short = positive(arguments.word("the length of a fade")?)?;
                let long = positive(arguments.word("the length of a move")?)?;
                film.tempo = Tempo { easing, short, long };
            }
            "counter" => {
                film.counter = if arguments.keyword("off") {
                    None
                } else {
                    let corner = named::<Corner>(arguments.word("a corner")?)?;
                    counter_scale = if arguments.keyword("scale") {
                        Some(text_scale(arguments.word("a scale")?, "the scale of the counter")?)
                    } else {
                        None
                    };
                    Some(Counter { corner, scale: 0 })
                };
            }
            _ => return Err(unknown_directive("film", &line[0])),
        }
        arguments.finish()?;
    }
    if let Some(counter) = &mut film.counter {
        counter.scale = counter_scale.unwrap_or(film.text_scale);
    }
    Ok(film)
}

/// The scale `word` gives, `what` it is: how many pixels a side a pixel
/// of the font is drawn, from 1 to 16.
fn text_scale(word: &Word<'_>, what: &'static str) -> Result<u32, StoryboardError> {
    let scale = count(word)?;
    if !(1..=u64::from(MOST_TEXT_SCALE)).contains(&scale) {
        return Err(error(
            StoryboardErrorKind::OutOfRange {
                what,
                range: "from 1 to 16",
                found: word.text.to_string(),
            },
            word.span,
        ));
    }
    Ok(u32::try_from(scale).expect("at most 16"))
}

fn read_palette(entry: &Entry<'_>, palette: &mut Palette) -> Result<(), StoryboardError> {
    for (line, end) in directives(entry)? {
        let mut arguments = Arguments::new(&line, end);
        while arguments.peek().is_some() {
            let word = arguments.word("a name")?;
            let entry_name = name(word, "the name of a hue")?;
            let value = hue(arguments.word("a hue")?, &Palette::default())?;
            if !palette.insert(entry_name, value) {
                return Err(error(
                    StoryboardErrorKind::Duplicate { what: "hue", name: entry_name.to_owned() },
                    word.span,
                ));
            }
        }
    }
    Ok(())
}

fn read_shot(
    entry: &Entry<'_>,
    arguments: &mut Arguments<'_, '_>,
    storyboard: &Storyboard,
) -> Result<Shot, StoryboardError> {
    let word = arguments.word("the name of the shot")?;
    let shot_name = name(word, "the name of a shot")?;
    if storyboard.shots.iter().any(|shot| shot.name == shot_name) {
        return Err(error(
            StoryboardErrorKind::Duplicate { what: "shot", name: shot_name.to_owned() },
            word.span,
        ));
    }
    let length_word = arguments.word("the length of the shot")?;
    let length = seconds(length_word)?;
    if length.get() <= 0.0 {
        return Err(error(
            StoryboardErrorKind::OutOfRange {
                what: "the length of a shot",
                range: "more than no time",
                found: length_word.text.to_string(),
            },
            length_word.span,
        ));
    }
    arguments.finish()?;
    let mut counter = ShotCounter::Film;
    let mut fade_out = None;
    for (line, end) in directives(entry)? {
        let mut arguments = Arguments::new(&line[1..], end);
        match &*line[0].text {
            "counter" => {
                counter = if arguments.keyword("off") {
                    ShotCounter::Off
                } else {
                    ShotCounter::At(named::<Corner>(arguments.word("a corner")?)?)
                };
            }
            "fade" => {
                if fade_out.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("fade"), line[0].span));
                }
                if !arguments.keyword("out") {
                    return Err(error(StoryboardErrorKind::Missing("out"), end));
                }
                if !arguments.keyword("at") {
                    return Err(error(StoryboardErrorKind::Missing("at"), end));
                }
                let word = arguments.word("a time")?;
                let at = seconds(word)?;
                if at >= length {
                    return Err(error(
                        StoryboardErrorKind::OutOfRange {
                            what: "when a shot fades out",
                            range: "before its end",
                            found: word.text.to_string(),
                        },
                        word.span,
                    ));
                }
                let easing =
                    arguments.optional_name::<Easing>().unwrap_or(storyboard.film.tempo.easing);
                fade_out = Some(FadeOut { at, easing });
            }
            _ => return Err(unknown_directive("shot", &line[0])),
        }
        arguments.finish()?;
    }
    Ok(Shot {
        name: shot_name.to_owned(),
        start: storyboard.length(),
        length,
        counter,
        fade_out,
        span: entry.head().span(),
    })
}
