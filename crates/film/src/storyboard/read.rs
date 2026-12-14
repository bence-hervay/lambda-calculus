//! Reading a storyboard: entries, then the directives of each.

use lambda_reduce::{CopiedValues, Strategy};
use lambda_syntax::Span;
use lambda_syntax::entries::{Entry, entries};

use super::error::{StoryboardError, StoryboardErrorKind};
use super::model::{
    Appearance, CameraKey, CameraTarget, Caption, CaptionPosition, Corner, Engine, Fade, Film, Fit,
    Layer, LayerIndex, MarkRule, MarkSpec, Motion, Palette, Place, Shot, ShotIndex, SourceSpec,
    StepStyle, StepsSpec, Storyboard,
};
use super::values::{
    Arguments, bare, colour, count, factor, frame_rate, frame_size, hue, name, named, percent,
    quoted, rate, seconds, time_range,
};
use super::words::{Word, lines, words};
use crate::colour::Rgb;
use crate::time::{Easing, Seconds};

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
    let mut storyboard =
        Storyboard { film, palette: Palette::default(), shots: Vec::new(), layers: Vec::new() };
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
        counter: None,
    };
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
                    let word = arguments.word("a scale")?;
                    let scale = count(word)?;
                    if !(1..=16).contains(&scale) {
                        return Err(error(
                            StoryboardErrorKind::OutOfRange {
                                what: "the scale of the font",
                                range: "from 1 to 16",
                                found: word.text.to_string(),
                            },
                            word.span,
                        ));
                    }
                    film.text_scale = u32::try_from(scale).expect("at most 16");
                }
            }
            "counter" => {
                film.counter = if arguments.keyword("off") {
                    None
                } else {
                    Some(named::<Corner>(arguments.word("a corner")?)?)
                };
            }
            _ => return Err(unknown_directive("film", &line[0])),
        }
        arguments.finish()?;
    }
    Ok(film)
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
    if let Some((line, _)) = directives(entry)?.first() {
        return Err(unknown_directive("shot", &line[0]));
    }
    Ok(Shot {
        name: shot_name.to_owned(),
        start: storyboard.length(),
        length,
        span: entry.head().span(),
    })
}

/// What a layer's directives say before they are put together.
struct LayerParts {
    source: Option<(SourceSpec, Span)>,
    engine: Option<(Engine, Span)>,
    steps: Option<StepsSpec>,
    fade: Fade,
    tint: Option<Rgb>,
    style: Option<StepStyle>,
    marks: Vec<MarkSpec>,
    cameras: Vec<CameraKey>,
    follow: Seconds,
    place: Place,
    appearance: Appearance,
    captions: Vec<Caption>,
}

fn read_layer(
    entry: &Entry<'_>,
    arguments: &mut Arguments<'_, '_>,
    storyboard: &Storyboard,
) -> Result<Layer, StoryboardError> {
    let word = arguments.word("the layer's shot and name, as shot/name")?;
    let full_name = bare(word, "shot/name")?;
    let (shot_name, layer_name) = full_name.split_once('/').ok_or_else(|| {
        error(
            StoryboardErrorKind::Expected { expected: "shot/name", found: full_name.to_owned() },
            word.span,
        )
    })?;
    name(&Word { text: shot_name.into(), span: word.span, quoted: false }, "the name of a shot")?;
    name(&Word { text: layer_name.into(), span: word.span, quoted: false }, "the name of a layer")?;
    let shot =
        storyboard.shots.iter().position(|shot| shot.name == shot_name).ok_or_else(|| {
            error(
                StoryboardErrorKind::Undefined { what: "shot", name: shot_name.to_owned() },
                word.span,
            )
        })?;
    if storyboard.layers.iter().any(|layer| layer.name == full_name) {
        return Err(error(
            StoryboardErrorKind::Duplicate { what: "layer", name: full_name.to_owned() },
            word.span,
        ));
    }
    arguments.finish()?;
    let length = storyboard.shots[shot].length;
    let within = |word: &Word<'_>, time: Seconds| {
        if time > length {
            Err(error(
                StoryboardErrorKind::OutOfRange {
                    what: "a time in a shot",
                    range: "within the shot's length",
                    found: word.text.to_string(),
                },
                word.span,
            ))
        } else {
            Ok(time)
        }
    };
    let mut parts = LayerParts {
        source: None,
        engine: None,
        steps: None,
        fade: Fade { length: Seconds::ZERO, easing: Easing::EaseInOut },
        tint: None,
        style: None,
        marks: Vec::new(),
        cameras: Vec::new(),
        follow: Seconds::new(0.3).expect("a time"),
        place: Place::Full,
        appearance: Appearance { enter: Seconds::ZERO, leave: None, fade: Seconds::ZERO },
        captions: Vec::new(),
    };
    for (line, end) in directives(entry)? {
        let directive = &line[0];
        let mut arguments = Arguments::new(&line[1..], end);
        match &*directive.text {
            "source" => {
                if parts.source.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("source"), directive.span));
                }
                let kind = arguments.word("term, exhibit or same")?;
                let source = match bare(kind, "term, exhibit or same")? {
                    "term" => {
                        let text = quoted(arguments.word("the term")?, "the term, quoted")?;
                        SourceSpec::Term {
                            text: text.to_owned(),
                            engine: Engine::Stepper(Strategy::NormalOrder),
                        }
                    }
                    "exhibit" => {
                        let word = arguments.word("the name of an exhibit")?;
                        let exhibit = name(word, "the name of an exhibit")?;
                        if crate::source::exhibit::exhibit(exhibit).is_none() {
                            return Err(error(
                                StoryboardErrorKind::Undefined {
                                    what: "exhibit",
                                    name: exhibit.to_owned(),
                                },
                                word.span,
                            ));
                        }
                        SourceSpec::Exhibit {
                            name: exhibit.to_owned(),
                            engine: Engine::Machine(CopiedValues::DEFAULT),
                        }
                    }
                    "same" => {
                        let word = arguments.word("the layer")?;
                        let other = bare(word, "a layer, as shot/name")?;
                        let index = storyboard.layers.iter().position(|layer| layer.name == other);
                        let index = index.ok_or_else(|| {
                            error(
                                StoryboardErrorKind::Undefined {
                                    what: "layer",
                                    name: other.to_owned(),
                                },
                                word.span,
                            )
                        })?;
                        SourceSpec::Same(LayerIndex(index))
                    }
                    _ => return Err(unknown_directive("source", kind)),
                };
                parts.source = Some((source, directive.span));
            }
            "engine" => {
                let kind = arguments.word("an engine")?;
                match bare(kind, "an engine")? {
                    "stepper" => {
                        let strategy =
                            arguments.optional_name::<Strategy>().unwrap_or(Strategy::NormalOrder);
                        if !strategy.reduces_everywhere() {
                            return Err(error(
                                StoryboardErrorKind::Expected {
                                    expected: "a strategy that reduces everywhere, normal-order or applicative-order",
                                    found: strategy.to_string(),
                                },
                                line[2].span,
                            ));
                        }
                        parts.engine = Some((Engine::Stepper(strategy), directive.span));
                    }
                    "machine" => {
                        let copied = if arguments.keyword("copy-limit") {
                            CopiedValues::up_to(count(arguments.word("a count of nodes")?)?)
                        } else {
                            CopiedValues::DEFAULT
                        };
                        parts.engine = Some((Engine::Machine(copied), directive.span));
                    }
                    _ => return Err(unknown_directive("engine", kind)),
                }
            }
            "steps" => parts.steps = Some(read_steps(&mut arguments)?),
            "fade" => {
                let word = arguments.word("the length of the fade")?;
                let length = within(word, seconds(word)?)?;
                let easing = arguments.optional_name().unwrap_or(Easing::EaseInOut);
                parts.fade = Fade { length, easing };
            }
            "tint" => {
                let word = arguments.word("a colour or a hue")?;
                parts.tint = Some(if word.text.starts_with('#') {
                    colour(word)?
                } else {
                    Rgb::of_hue(hue(word, &storyboard.palette)?)
                });
            }
            "style" => {
                if parts.style.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("style"), directive.span));
                }
                parts.style = Some(read_style(&mut arguments)?);
            }
            "mark" => {
                let mark = read_mark(&mut arguments, &storyboard.palette)?;
                if parts.marks.iter().any(|other| other.name == mark.0.name) {
                    return Err(error(
                        StoryboardErrorKind::Duplicate { what: "mark", name: mark.0.name },
                        mark.1,
                    ));
                }
                parts.marks.push(mark.0);
            }
            "camera" => {
                let key = read_camera(&mut arguments, &within)?;
                if let TargetWords::Mark((mark_name, span)) = &key.target {
                    if !parts.marks.iter().any(|mark| &mark.name == mark_name) {
                        return Err(error(
                            StoryboardErrorKind::Undefined {
                                what: "mark",
                                name: mark_name.clone(),
                            },
                            *span,
                        ));
                    }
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
                        TargetWords::Mark((mark_name, _)) => CameraTarget::Mark(mark_name),
                    },
                    fit: key.fit,
                    margin: key.margin,
                    easing: key.easing,
                    over: key.over,
                });
            }
            "follow" => parts.follow = seconds(arguments.word("a time")?)?,
            "place" => {
                let kind = arguments.word("full, inset or cell")?;
                parts.place = match bare(kind, "full, inset or cell")? {
                    "full" => Place::Full,
                    "inset" => {
                        let corner = named::<Corner>(arguments.word("a corner")?)?;
                        let word = arguments.word("the part of the width")?;
                        let fraction = percent(word)?;
                        if fraction <= 0.0 {
                            return Err(error(
                                StoryboardErrorKind::OutOfRange {
                                    what: "the width of an inset",
                                    range: "more than 0%",
                                    found: word.text.to_string(),
                                },
                                word.span,
                            ));
                        }
                        Place::Inset { corner, fraction }
                    }
                    "cell" => read_cell(&mut arguments)?,
                    _ => return Err(unknown_directive("place", kind)),
                };
            }
            "appear" => {
                if !arguments.keyword("at") {
                    return Err(error(StoryboardErrorKind::Missing("at"), end));
                }
                let word = arguments.word("a time")?;
                parts.appearance.enter = within(word, seconds(word)?)?;
                if arguments.keyword("fade") {
                    parts.appearance.fade = seconds(arguments.word("a time")?)?;
                }
            }
            "leave" => {
                if !arguments.keyword("at") {
                    return Err(error(StoryboardErrorKind::Missing("at"), end));
                }
                let word = arguments.word("a time")?;
                parts.appearance.leave = Some(within(word, seconds(word)?)?);
            }
            "caption" => {
                let word = arguments.word("the times of the caption, such as 0.5s..3s")?;
                let (from, to) = time_range(word)?;
                within(word, to)?;
                let text = quoted(arguments.word("the text")?, "the text, quoted")?;
                let position =
                    arguments.optional_name::<CaptionPosition>().unwrap_or(CaptionPosition::Top);
                parts.captions.push(Caption { from, to, text: text.to_owned(), position });
            }
            _ => return Err(unknown_directive("layer", directive)),
        }
        arguments.finish()?;
    }
    let (source, _) = parts
        .source
        .ok_or_else(|| error(StoryboardErrorKind::Required("source"), entry.head().span()))?;
    let source = match (source, parts.engine) {
        (SourceSpec::Term { text, .. }, Some((engine, _))) => SourceSpec::Term { text, engine },
        (SourceSpec::Exhibit { name, .. }, Some((engine, _))) => {
            SourceSpec::Exhibit { name, engine }
        }
        (SourceSpec::Same(_), Some((_, span))) => {
            return Err(error(
                StoryboardErrorKind::Unexpected(
                    "engine: a layer that shows the same reduction has its engine".into(),
                ),
                span,
            ));
        }
        (source, None) => source,
    };
    if parts.cameras.is_empty() {
        parts.cameras.push(CameraKey {
            at: Seconds::ZERO,
            target: CameraTarget::Whole,
            fit: Fit::Keep,
            margin: 0.05,
            easing: Easing::EaseInOut,
            over: Seconds::ZERO,
        });
    }
    Ok(Layer {
        name: full_name.to_owned(),
        shot: ShotIndex(shot),
        source,
        steps: parts.steps.unwrap_or(StepsSpec::Hold),
        tint: parts.tint,
        fade: parts.fade,
        style: parts.style.unwrap_or(StepStyle::Move(Motion::DEFAULT)),
        marks: parts.marks,
        cameras: parts.cameras,
        follow: parts.follow,
        place: parts.place,
        appearance: parts.appearance,
        captions: parts.captions,
        span: entry.head().span(),
    })
}

fn read_steps(arguments: &mut Arguments<'_, '_>) -> Result<StepsSpec, StoryboardError> {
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
            let easing = arguments.optional_name().unwrap_or(Easing::Linear);
            StepsSpec::Ramp { from, to, easing }
        }
        "fill" => {
            let easing = arguments.optional_name().unwrap_or(Easing::Linear);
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
fn read_cell(arguments: &mut Arguments<'_, '_>) -> Result<Place, StoryboardError> {
    const CELL: &str = "a cell such as 2,1";
    const GRID: &str = "a grid such as 4x3";
    let cell = arguments.word(CELL)?;
    let pair = |word: &Word<'_>, separator: char, what: &'static str| {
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
    };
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

fn read_style(arguments: &mut Arguments<'_, '_>) -> Result<StepStyle, StoryboardError> {
    let kind = arguments.word("move or fade")?;
    Ok(match bare(kind, "move or fade")? {
        "fade" => StepStyle::Fade,
        "move" => {
            let mut motion = Motion::DEFAULT;
            let mut given: Vec<&str> = Vec::new();
            let mut easing = None;
            while let Some(word) = arguments.peek() {
                let text = if word.quoted { "" } else { &*word.text };
                let phase: Option<(&'static str, &mut Seconds)> = match text {
                    "highlight" => Some(("highlight", &mut motion.highlight)),
                    "travel" => Some(("travel", &mut motion.travel)),
                    "dissolve" => Some(("dissolve", &mut motion.dissolve)),
                    "reflow" => Some(("reflow", &mut motion.reflow)),
                    _ => None,
                };
                let span = word.span;
                if let Some((name, length)) = phase {
                    if given.contains(&name) {
                        return Err(error(StoryboardErrorKind::Repeated(name), span));
                    }
                    given.push(name);
                    arguments.keyword(name);
                    *length = seconds(arguments.word("a time")?)?;
                } else if easing.is_none() {
                    easing = Some(named::<Easing>(arguments.word("an easing")?)?);
                } else {
                    break;
                }
            }
            if let Some(easing) = easing {
                motion.easing = easing;
            }
            StepStyle::Move(motion)
        }
        _ => return Err(unknown_directive("style", kind)),
    })
}

fn read_mark(
    arguments: &mut Arguments<'_, '_>,
    palette: &Palette,
) -> Result<(MarkSpec, Span), StoryboardError> {
    let word = arguments.word("the name of the mark")?;
    let mark_name = name(word, "the name of a mark")?;
    let kind = arguments.word("redex, argument, contractum or term")?;
    let rule = match bare(kind, "redex, argument, contractum or term")? {
        "redex" => MarkRule::Redex,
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

/// What a camera directive says, its mark not yet checked.
struct CameraWords {
    at: Seconds,
    target: TargetWords,
    fit: Fit,
    margin: f64,
    easing: Easing,
    over: Seconds,
}

/// A target with the span of its mark's name.
enum TargetWords {
    Whole,
    Mark((String, Span)),
}

fn read_camera(
    arguments: &mut Arguments<'_, '_>,
    within: &dyn Fn(&Word<'_>, Seconds) -> Result<Seconds, StoryboardError>,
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
    let kind = arguments.word("whole or mark")?;
    let target = match bare(kind, "whole or mark")? {
        "whole" => TargetWords::Whole,
        "mark" => {
            let word = arguments.word("the mark")?;
            TargetWords::Mark((name(word, "the name of a mark")?.to_owned(), word.span))
        }
        _ => return Err(unknown_directive("camera", kind)),
    };
    let mut camera = CameraWords {
        at,
        target,
        fit: Fit::Keep,
        margin: 0.05,
        easing: Easing::EaseInOut,
        over: Seconds::ZERO,
    };
    while let Some(word) = arguments.peek() {
        if arguments.keyword("keep") {
            camera.fit = Fit::Keep;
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
