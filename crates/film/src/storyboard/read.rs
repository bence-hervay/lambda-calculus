//! Reading a storyboard: entries, then the directives of each.

use std::path::PathBuf;

use lambda_library::components::display::interleaved::Cycles;
use lambda_reduce::{CopiedValues, Strategy};
use lambda_syntax::Span;
use lambda_syntax::entries::{Entry, entries};

use super::error::{StoryboardError, StoryboardErrorKind};
use super::model::{
    Appearance, Average, Beat, BeatPosition, Beats, CameraKey, CameraTarget, Caption,
    CaptionPosition, Card, Contrast, CopyTint, Corner, Counter, Engine, Fade, FadeOut, Film, Fit,
    Flight, Ground, Layer, LayerIndex, MarkRule, MarkSpec, Motion, Move, Newest, Outcome, Pace,
    PageCells, Palette, Place, Replay, RunDrawing, RunIndex, RunRegion, RunSpec, RunView,
    RunWindow, Said, Shot, ShotCounter, ShotIndex, SourceSpec, StandsFor, StepStyle, StepsSpec,
    Storyboard, Stretch, Tempo, Tone, Turn,
};
use super::values::{
    Arguments, MOST_TEXT_SCALE, bare, colour, count, factor, frame_rate, frame_size, hue, name,
    named, percent, quoted, rate, seconds, time_range,
};
use super::words::{Word, lines, words};
use crate::colour::Rgb;
use crate::picture::PictureBox;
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

/// What a layer's directives say before they are put together.
struct LayerParts {
    source: Option<(SourceSpec, Span)>,
    engine: Option<(Engine, Span)>,
    steps: Option<(StepsSpec, Span)>,
    beats: Vec<Beat>,
    fade: Fade,
    tint: Option<Rgb>,
    border: Option<Rgb>,
    ground: Option<(Ground, Span)>,
    regions: Vec<(RunRegion, Rgb)>,
    tone: Option<(Tone, Span)>,
    whitens: Option<Seconds>,
    style: Option<StepStyle>,
    marks: Vec<MarkSpec>,
    cameras: Vec<CameraKey>,
    follow: Seconds,
    settle: Option<(Seconds, Span)>,
    place: Place,
    appearance: Appearance,
    captions: Vec<Caption>,
    fly: Option<(Flight, Span)>,
    moves: Vec<Move>,
    average: Option<(Average, Span)>,
    stretch: Option<(Stretch, Span)>,
    /// When the display rises to full contrast, the span of the directive
    /// and that of its time.
    contrast: Option<(Contrast, Span, Span)>,
    turn: Option<(Turn, Span)>,
    newest: Option<(Newest, Span)>,
    /// Where a card's result is said to unfold into a screen, if it is.
    screen: Option<Span>,
    /// Where a camera first looks at a display, if one does.
    display_camera: Option<Span>,
    card: Card,
    /// When a card starts to replay what it shows, if it does, as written
    /// and where.
    replay: Option<(Seconds, String, Span)>,
}

fn read_layer(
    entry: &Entry<'_>,
    arguments: &mut Arguments<'_, '_>,
    storyboard: &Storyboard,
) -> Result<Layer, StoryboardError> {
    // Every easing a layer does not name is the film's.
    let tempo = storyboard.film.tempo;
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
        beats: Vec::new(),
        fade: Fade { length: Seconds::ZERO, easing: Easing::Smoother },
        tint: None,
        border: None,
        ground: None,
        regions: Vec::new(),
        tone: None,
        whitens: None,
        style: None,
        marks: Vec::new(),
        cameras: Vec::new(),
        follow: Seconds::new(0.3).expect("a time"),
        settle: None,
        place: Place::Full,
        appearance: Appearance { enter: Seconds::ZERO, leave: None, fade: Seconds::ZERO },
        captions: Vec::new(),
        fly: None,
        moves: Vec::new(),
        average: None,
        stretch: None,
        contrast: None,
        turn: None,
        newest: None,
        screen: None,
        display_camera: None,
        card: Card::default(),
        replay: None,
    };
    for (line, end) in directives(entry)? {
        let directive = &line[0];
        let mut arguments = Arguments::new(&line[1..], end);
        match &*directive.text {
            "source" => {
                if parts.source.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("source"), directive.span));
                }
                const KINDS: &str = "term, exhibit, run, page or same";
                let kind = arguments.word(KINDS)?;
                let source = match bare(kind, KINDS)? {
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
                    view @ ("run" | "page") => {
                        let word = arguments.word("the name of a run")?;
                        let run_name = name(word, "the name of a run")?;
                        let run = storyboard.runs.iter().position(|run| run.name == run_name);
                        let run = run.ok_or_else(|| {
                            error(
                                StoryboardErrorKind::Undefined {
                                    what: "run",
                                    name: run_name.to_owned(),
                                },
                                word.span,
                            )
                        })?;
                        let view = if view == "run" { RunView::Term } else { RunView::Page };
                        SourceSpec::Run { run: RunIndex(run), view }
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
            "steps" => {
                parts.steps = Some((read_steps(&mut arguments, tempo.easing)?, directive.span));
            }
            "beat" => {
                let word = arguments.word("the time of the beat")?;
                let at = within(word, seconds(word)?)?;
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
                if !arguments.keyword("at") {
                    return Err(error(StoryboardErrorKind::Missing("at"), word.span));
                }
                let position = read_beat_position(&mut arguments)?;
                let pace = if arguments.keyword("exp") {
                    if !arguments.keyword("first") {
                        return Err(error(StoryboardErrorKind::Missing("first"), end));
                    }
                    let first = positive(arguments.word("how long the first step takes")?)?;
                    if !arguments.keyword("double") {
                        return Err(error(StoryboardErrorKind::Missing("double"), end));
                    }
                    let double = positive(arguments.word("the time the rate doubles in")?)?;
                    Pace::Exponential { first, double }
                } else {
                    Pace::Eased(arguments.optional_name().unwrap_or(tempo.easing))
                };
                parts.beats.push(Beat { at, position, pace });
            }
            "pace" => {
                // pace end COMPONENT N at TIME first LENGTH ratio R floor LENGTH [EASING]
                let word = arguments.word("end")?;
                if bare(word, "end")? != "end" {
                    return Err(unknown_directive("pace", word));
                }
                let component =
                    name(arguments.word("a component")?, "the name of a component")?.to_owned();
                let word = arguments.word("which application")?;
                let nth =
                    u32::try_from(count(word)?).ok().filter(|&nth| nth > 0).ok_or_else(|| {
                        error(
                            StoryboardErrorKind::OutOfRange {
                                what: "which application",
                                range: "from 1, the first",
                                found: word.text.to_string(),
                            },
                            word.span,
                        )
                    })?;
                if !arguments.keyword("at") {
                    return Err(error(StoryboardErrorKind::Missing("at"), end));
                }
                let word = arguments.word("a time")?;
                let mut at = within(word, seconds(word)?)?;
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
                if !arguments.keyword("first") {
                    return Err(error(StoryboardErrorKind::Missing("first"), end));
                }
                let first = positive(arguments.word("how long the next application takes")?)?;
                if !arguments.keyword("ratio") {
                    return Err(error(StoryboardErrorKind::Missing("ratio"), end));
                }
                let word = arguments.word("the part one application's time is of the last's")?;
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
                if !arguments.keyword("floor") {
                    return Err(error(StoryboardErrorKind::Missing("floor"), end));
                }
                let floor = positive(arguments.word("the shortest time paced")?)?;
                let easing = arguments.optional_name().unwrap_or(tempo.easing);
                parts.beats.push(Beat {
                    at,
                    position: BeatPosition::End { component: component.clone(), nth },
                    pace: Pace::Eased(easing),
                });
                let mut length = first.get();
                let mut next = nth;
                while length >= floor.get() {
                    next += 1;
                    at = within(word, at.plus(Seconds::new(length).expect("a time")))?;
                    parts.beats.push(Beat {
                        at,
                        position: BeatPosition::End { component: component.clone(), nth: next },
                        pace: Pace::Eased(easing),
                    });
                    length *= ratio;
                }
            }
            "fade" => {
                let word = arguments.word("the length of the fade")?;
                let length = within(word, seconds(word)?)?;
                let easing = arguments.optional_name().unwrap_or(tempo.easing);
                parts.fade = Fade { length, easing };
            }
            "tint" => {
                parts.tint =
                    Some(read_colour(arguments.word("a colour or a hue")?, &storyboard.palette)?);
            }
            "border" => {
                parts.border =
                    Some(read_colour(arguments.word("a colour or a hue")?, &storyboard.palette)?);
            }
            "ground" => {
                if parts.ground.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("ground"), directive.span));
                }
                let ground = named::<Ground>(arguments.word("what the layer stands on")?)?;
                parts.ground = Some((ground, directive.span));
            }
            "region" => {
                let word = arguments.word("a region of a run")?;
                let region = named::<RunRegion>(word)?;
                if parts.regions.iter().any(|(other, _)| *other == region) {
                    return Err(error(
                        StoryboardErrorKind::Duplicate {
                            what: "region",
                            name: region.name().to_owned(),
                        },
                        word.span,
                    ));
                }
                let colour_word = arguments.word("a colour, or hue and a hue")?;
                let colour_of = if colour_word.text == "hue" {
                    Rgb::of_hue(hue(arguments.word("a hue")?, &storyboard.palette)?)
                } else {
                    colour(colour_word)?
                };
                parts.regions.push((region, colour_of));
            }
            "tone" => {
                if parts.tone.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("tone"), directive.span));
                }
                let kind = arguments.word("linear or gamma")?;
                let tone = match bare(kind, "linear or gamma")? {
                    "linear" => Tone::LINEAR,
                    "gamma" => {
                        let word = arguments.word("a power")?;
                        let power: f32 = word.text.parse().map_err(|_| {
                            error(
                                StoryboardErrorKind::Expected {
                                    expected: "a power above 0, at most 4",
                                    found: word.text.to_string(),
                                },
                                word.span,
                            )
                        })?;
                        Tone::gamma(power).ok_or_else(|| {
                            error(
                                StoryboardErrorKind::Expected {
                                    expected: "a power above 0, at most 4",
                                    found: word.text.to_string(),
                                },
                                word.span,
                            )
                        })?
                    }
                    _ => return Err(unknown_directive("tone", kind)),
                };
                parts.tone = Some((tone, directive.span));
            }
            "style" => {
                if parts.style.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("style"), directive.span));
                }
                parts.style = Some(read_style(&mut arguments, &storyboard.palette)?);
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
                let key = read_camera(&mut arguments, &within, tempo.easing)?;
                if matches!(key.target, TargetWords::Display) {
                    parts.display_camera.get_or_insert(directive.span);
                }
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
            }
            "follow" => parts.follow = seconds(arguments.word("a time")?)?,
            "settle" => {
                let word = arguments.word("a time")?;
                parts.settle = Some((seconds(word)?, word.span));
            }
            "place" => parts.place = read_place(&mut arguments)?,
            "move" => {
                if !arguments.keyword("at") {
                    return Err(error(StoryboardErrorKind::Missing("at"), end));
                }
                let word = arguments.word("a time")?;
                let at = within(word, seconds(word)?)?;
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
                    storyboard.film.tempo.long
                };
                if !arguments.keyword("to") {
                    return Err(error(StoryboardErrorKind::Missing("to"), end));
                }
                let to = read_place(&mut arguments)?;
                parts.moves.push(Move { at, over, to });
            }
            "title" => {
                if parts.card.title.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("title"), directive.span));
                }
                let text = quoted(arguments.word("the title")?, "the title, quoted")?;
                if !arguments.keyword("at") {
                    return Err(error(StoryboardErrorKind::Missing("at"), end));
                }
                let word = arguments.word("a time")?;
                let at = within(word, seconds(word)?)?;
                parts.card.title = Some((text.to_owned(), at));
            }
            "example" => {
                if parts.card.example.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("example"), directive.span));
                }
                // Each beat at its keyword, none before the one before it.
                let mut times = [Seconds::ZERO; 5];
                let keywords = ["at", "spread", "rise", "gather", "white"];
                let mut latest = Seconds::ZERO;
                for (index, keyword) in keywords.into_iter().enumerate() {
                    if !arguments.keyword(keyword) {
                        return Err(error(StoryboardErrorKind::Missing(keyword), end));
                    }
                    let word = arguments.word("a time")?;
                    let time = within(word, seconds(word)?)?;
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
            }
            "say" => {
                let text = quoted(arguments.word("the words")?, "the words, quoted")?;
                let kind = arguments.word("argument N or function")?;
                let stands_for = match bare(kind, "argument N or function")? {
                    "function" => {
                        let function = StandsFor::Function;
                        if parts.card.said.iter().any(|said| said.stands_for == function) {
                            return Err(error(
                                StoryboardErrorKind::Repeated("function"),
                                kind.span,
                            ));
                        }
                        function
                    }
                    "argument" => {
                        let word = arguments.word("the argument's number, from 1")?;
                        let number = count(word)?;
                        let number = u32::try_from(number)
                            .ok()
                            .filter(|&number| (1..=64).contains(&number))
                            .ok_or_else(|| {
                                error(
                                    StoryboardErrorKind::OutOfRange {
                                        what: "an argument",
                                        range: "from 1 to 64",
                                        found: word.text.to_string(),
                                    },
                                    word.span,
                                )
                            })?;
                        if parts
                            .card
                            .said
                            .iter()
                            .any(|said| said.stands_for == StandsFor::Argument(number))
                        {
                            return Err(error(
                                StoryboardErrorKind::Repeated("argument"),
                                word.span,
                            ));
                        }
                        StandsFor::Argument(number)
                    }
                    _ => return Err(unknown_directive("say", kind)),
                };
                let colour = read_named_colour(&mut arguments, &storyboard.palette)?;
                parts.card.said.push(Said { text: text.to_owned(), stands_for, colour });
            }
            "result" => {
                if parts.card.result.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("result"), directive.span));
                }
                let text = quoted(arguments.word("the result")?, "the result, quoted")?;
                let colour = read_named_colour(&mut arguments, &storyboard.palette)?;
                if !arguments.keyword("at") {
                    return Err(error(StoryboardErrorKind::Missing("at"), end));
                }
                let word = arguments.word("a time")?;
                let turns = within(word, seconds(word)?)?;
                let mut unfolds = None;
                if arguments.keyword("unfold") {
                    let word = arguments.word("a time")?;
                    let at = within(word, seconds(word)?)?;
                    if at < turns {
                        return Err(error(
                            StoryboardErrorKind::OutOfRange {
                                what: "when the result unfolds",
                                range: "once the term has turned to its colour",
                                found: word.text.to_string(),
                            },
                            word.span,
                        ));
                    }
                    unfolds = Some(at);
                    parts.screen = Some(word.span);
                }
                if !arguments.keyword("land") {
                    return Err(error(StoryboardErrorKind::Missing("land"), end));
                }
                let word = arguments.word("a time")?;
                let lands = within(word, seconds(word)?)?;
                if lands < unfolds.unwrap_or(turns) {
                    return Err(error(
                        StoryboardErrorKind::OutOfRange {
                            what: "when the result lands",
                            range: "once the term has turned to its colour and unfolded",
                            found: word.text.to_string(),
                        },
                        word.span,
                    ));
                }
                let text = text.to_owned();
                parts.card.result = Some(Outcome { text, colour, turns, unfolds, lands });
            }
            "replay" => {
                if parts.replay.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("replay"), directive.span));
                }
                if !arguments.keyword("at") {
                    return Err(error(StoryboardErrorKind::Missing("at"), end));
                }
                let word = arguments.word("a time")?;
                let at = within(word, seconds(word)?)?;
                parts.replay = Some((at, word.text.to_string(), word.span));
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
            "whiten" => {
                if parts.whitens.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("whiten"), directive.span));
                }
                if !arguments.keyword("at") {
                    return Err(error(StoryboardErrorKind::Missing("at"), end));
                }
                let word = arguments.word("a time")?;
                parts.whitens = Some(within(word, seconds(word)?)?);
            }
            "average" => {
                if parts.average.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("average"), directive.span));
                }
                let ((at, _), over) = read_at_over(&mut arguments, &within, end)?;
                let easing = arguments.optional_name::<Easing>().unwrap_or(tempo.easing);
                parts.average = Some((Average { at, over, easing }, directive.span));
            }
            "stretch" => {
                if parts.stretch.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("stretch"), directive.span));
                }
                let ((at, _), over) = read_at_over(&mut arguments, &within, end)?;
                let easing = arguments.optional_name::<Easing>().unwrap_or(tempo.easing);
                parts.stretch = Some((Stretch { at, over, easing }, directive.span));
            }
            "contrast" => {
                if parts.contrast.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("contrast"), directive.span));
                }
                let ((at, written), over) = read_at_over(&mut arguments, &within, end)?;
                let easing = arguments.optional_name::<Easing>().unwrap_or(tempo.easing);
                parts.contrast = Some((Contrast { at, over, easing }, directive.span, written));
            }
            "turn" => {
                if parts.turn.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("turn"), directive.span));
                }
                let colour = read_named_colour(&mut arguments, &storyboard.palette)?;
                let ((at, _), over) = read_at_over(&mut arguments, &within, end)?;
                let back = if arguments.keyword("back") {
                    let ((back, written), over_back) = read_at_over(&mut arguments, &within, end)?;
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
                let easing = arguments.optional_name::<Easing>().unwrap_or(tempo.easing);
                parts.turn = Some((Turn { colour, at, over, back, easing }, directive.span));
            }
            "new" => {
                if parts.newest.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("new"), directive.span));
                }
                let colour = read_named_colour(&mut arguments, &storyboard.palette)?;
                if !arguments.keyword("fade") {
                    return Err(error(StoryboardErrorKind::Missing("fade"), end));
                }
                let fades = seconds(arguments.word("a time")?)?;
                parts.newest = Some((Newest { colour, fades }, directive.span));
            }
            "fly" => {
                if parts.fly.is_some() {
                    return Err(error(StoryboardErrorKind::Repeated("fly"), directive.span));
                }
                if !arguments.keyword("at") {
                    return Err(error(StoryboardErrorKind::Missing("at"), end));
                }
                let word = arguments.word("a time")?;
                let at = within(word, seconds(word)?)?;
                if !arguments.keyword("over") {
                    return Err(error(StoryboardErrorKind::Missing("over"), end));
                }
                let over = seconds(arguments.word("a time")?)?;
                if !arguments.keyword("to") {
                    return Err(error(StoryboardErrorKind::Missing("to"), end));
                }
                let word = arguments.word("the layer that shows the region, as shot/name")?;
                let other = bare(word, "a layer, as shot/name")?;
                // An earlier layer of the same shot, drawn first in a frame.
                let to = storyboard
                    .layers
                    .iter()
                    .position(|layer| layer.name == other && layer.shot == ShotIndex(shot))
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
                if !storyboard.layers[to].regions.iter().any(|&(coloured, _)| coloured == region) {
                    return Err(error(
                        StoryboardErrorKind::Unexpected(format!(
                            "fly: {other} does not colour the region {region}"
                        )),
                        word.span,
                    ));
                }
                let easing = arguments.optional_name::<Easing>().unwrap_or(tempo.easing);
                let flight = Flight { at, over, to: LayerIndex(to), region, easing };
                parts.fly = Some((flight, directive.span));
            }
            "caption" => {
                let word = arguments.word("the times of the caption, such as 0.5s..3s")?;
                let (from, to) = time_range(word)?;
                within(word, to)?;
                let text = quoted(arguments.word("the text")?, "the text, quoted")?;
                let on = if arguments.peek().is_some_and(|word| word.text == "on") {
                    arguments.word("on")?;
                    Some(named::<RunRegion>(arguments.word("the region it is written on")?)?)
                } else {
                    None
                };
                let position = match on {
                    Some(_) => CaptionPosition::Top,
                    None => {
                        arguments.optional_name::<CaptionPosition>().unwrap_or(CaptionPosition::Top)
                    }
                };
                parts.captions.push(Caption { from, to, text: text.to_owned(), position, on });
            }
            _ => return Err(unknown_directive("layer", directive)),
        }
        arguments.finish()?;
    }
    if let (Some((_, span)), false) = (parts.steps, parts.beats.is_empty()) {
        return Err(error(
            StoryboardErrorKind::Unexpected("steps: a layer paced by beats has no steps".into()),
            span,
        ));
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
        (SourceSpec::Run { .. }, Some((_, span))) => {
            return Err(error(
                StoryboardErrorKind::Unexpected(
                    "engine: a run's term is reduced by the machine its run was journaled for"
                        .into(),
                ),
                span,
            ));
        }
        (source, None) => source,
    };
    if let (Some(&(region, _)), false) =
        (parts.regions.first(), matches!(source, SourceSpec::Run { view: RunView::Term, .. }))
    {
        return Err(error(
            StoryboardErrorKind::Unexpected(format!(
                "region {region}: regions are found in a run's term"
            )),
            entry.head().span(),
        ));
    }
    if let (Some((_, span)), false) =
        (parts.settle, matches!(source, SourceSpec::Run { view: RunView::Term, .. }))
    {
        return Err(error(
            StoryboardErrorKind::Unexpected(
                "settle: a camera settles on a run's term, which can be read at any step".into(),
            ),
            span,
        ));
    }
    let page = matches!(source, SourceSpec::Run { view: RunView::Page, .. });
    let drawn_on = match &source {
        SourceSpec::Exhibit { name, .. } => crate::source::exhibit::exhibit(name)
            .and_then(crate::source::exhibit::Exhibit::interleaved)
            .is_some(),
        SourceSpec::Term { .. } | SourceSpec::Same(_) | SourceSpec::Run { .. } => false,
    };
    if let (Some((_, span)), false) = (parts.average, drawn_on) {
        return Err(error(
            StoryboardErrorKind::Unexpected(
                "average: an exhibit's term that becomes an interleaved display is averaged".into(),
            ),
            span,
        ));
    }
    if let (Some((_, span)), false) = (parts.stretch, page || parts.average.is_some()) {
        return Err(error(
            StoryboardErrorKind::Unexpected(
                "stretch: a page's display is stretched, or a display once averaged".into(),
            ),
            span,
        ));
    }
    if let Some((contrast, span, written)) = parts.contrast {
        if !page && parts.average.is_none() {
            return Err(error(
                StoryboardErrorKind::Unexpected(
                    "contrast: a page's display rises to full contrast, or a display once averaged"
                        .into(),
                ),
                span,
            ));
        }
        if let Some((stretch, _)) = parts.stretch
            && contrast.at < stretch.at.plus(stretch.over)
        {
            return Err(error(
                StoryboardErrorKind::OutOfRange {
                    what: "when a display rises to full contrast",
                    range: "once it is stretched to its calibration",
                    found: contrast.at.to_string(),
                },
                written,
            ));
        }
    }
    if let (Some((Ground::Display, span)), false) = (parts.ground, page) {
        return Err(error(
            StoryboardErrorKind::Unexpected(
                "ground display: a page stands on its display alone".into(),
            ),
            span,
        ));
    }
    if let (Some((_, span)), false) = (parts.turn, page) {
        return Err(error(
            StoryboardErrorKind::Unexpected("turn: a page's display turns".into()),
            span,
        ));
    }
    if let (Some((_, span)), false) =
        (parts.newest, matches!(source, SourceSpec::Run { view: RunView::Page, .. }))
    {
        return Err(error(
            StoryboardErrorKind::Unexpected("new: a page shows the text it writes new".into()),
            span,
        ));
    }
    if let Some(span) = parts.screen {
        let screen = match &source {
            SourceSpec::Exhibit { name, .. } => crate::source::exhibit::exhibit(name)
                .and_then(crate::source::exhibit::Exhibit::screen),
            SourceSpec::Term { .. } | SourceSpec::Same(_) | SourceSpec::Run { .. } => None,
        };
        if screen.is_none() {
            return Err(error(
                StoryboardErrorKind::Unexpected(
                    "unfold: a result unfolds into a screen when it is an exhibit's display".into(),
                ),
                span,
            ));
        }
    }
    if let (Some(span), false) =
        (parts.display_camera, matches!(source, SourceSpec::Run { view: RunView::Term, .. }))
    {
        return Err(error(
            StoryboardErrorKind::Unexpected("camera: a display is found in a run's term".into()),
            span,
        ));
    }
    let card = &parts.card;
    if !card.said.is_empty() && card.example.is_none() {
        return Err(error(
            StoryboardErrorKind::Unexpected("say: words are said in an example".into()),
            entry.head().span(),
        ));
    }
    if card.example.is_some() && card.said.is_empty() {
        return Err(error(
            StoryboardErrorKind::Unexpected("example: an example says some words".into()),
            entry.head().span(),
        ));
    }
    if card.example.is_some()
        && !matches!(source, SourceSpec::Term { .. } | SourceSpec::Exhibit { .. })
    {
        return Err(error(
            StoryboardErrorKind::Unexpected(
                "example: the words of an example stand for parts of a term or an exhibit".into(),
            ),
            entry.head().span(),
        ));
    }
    if let Some((at, written, span)) = &parts.replay {
        let (Some(beats), Some(first)) = (card.example, parts.moves.first()) else {
            return Err(error(
                StoryboardErrorKind::Unexpected(
                    "replay: a card replays from its example to its first move".into(),
                ),
                *span,
            ));
        };
        if *at < first.at || first.at <= beats.appears {
            return Err(error(
                StoryboardErrorKind::OutOfRange {
                    what: "when a card replays",
                    range: "no earlier than its first move, which comes after its example",
                    found: written.clone(),
                },
                *span,
            ));
        }
        parts.card.replay = Some(Replay { at: *at, from: beats.appears, to: first.at });
    }
    let card = &parts.card;
    let is_card = card.title.is_some() || card.example.is_some() || card.result.is_some();
    // A card's counts are laid out for the most bits of any state of its
    // term, which the stepper alone keeps.
    if is_card
        && !matches!(
            source,
            SourceSpec::Term { engine: Engine::Stepper(_), .. }
                | SourceSpec::Exhibit { engine: Engine::Stepper(_), .. }
        )
    {
        return Err(error(
            StoryboardErrorKind::Unexpected(
                "engine: a card shows a term or an exhibit reduced by the stepper".into(),
            ),
            entry.head().span(),
        ));
    }
    let card = is_card.then(|| parts.card.clone());
    if parts.cameras.is_empty() {
        parts.cameras.push(CameraKey {
            at: Seconds::ZERO,
            target: CameraTarget::Whole,
            area: None,
            fit: Fit::Keep,
            margin: 0.05,
            easing: tempo.easing,
            over: Seconds::ZERO,
        });
    }
    Ok(Layer {
        name: full_name.to_owned(),
        shot: ShotIndex(shot),
        source,
        steps: parts.steps.map_or(StepsSpec::Hold, |(steps, _)| steps),
        beats: parts.beats,
        tint: parts.tint,
        border: parts.border,
        ground: parts.ground.map_or(Ground::Frame, |(ground, _)| ground),
        regions: parts.regions,
        tone: parts.tone.map_or(Tone::LINEAR, |(tone, _)| tone),
        whitens: parts.whitens,
        fade: parts.fade,
        style: parts.style.unwrap_or(StepStyle::Move(Motion::DEFAULT)),
        marks: parts.marks,
        cameras: parts.cameras,
        follow: parts.follow,
        settle: parts.settle.map_or(Seconds::ZERO, |(settle, _)| settle),
        place: parts.place,
        appearance: parts.appearance,
        captions: parts.captions,
        fly: parts.fly.map(|(flight, _)| flight),
        moves: parts.moves,
        average: parts.average.map(|(average, _)| average),
        stretch: parts.stretch.map(|(stretch, _)| stretch),
        contrast: parts.contrast.map(|(contrast, _, _)| contrast),
        turn: parts.turn.map(|(turn, _)| turn),
        newest: parts.newest.map(|(newest, _)| newest),
        card,
        span: entry.head().span(),
    })
}

/// The policy a run is journaled with unless it says otherwise: every
/// application reduced, the loop that shows the text descended into.
const RUN_POLICY: &str = "reduce,model_llama_shown=descend,model_llama_drawn_shown=descend";

fn read_run(
    entry: &Entry<'_>,
    arguments: &mut Arguments<'_, '_>,
    storyboard: &Storyboard,
) -> Result<RunSpec, StoryboardError> {
    let word = arguments.word("the name of the run")?;
    let run_name = name(word, "the name of a run")?;
    if storyboard.runs.iter().any(|run| run.name == run_name) {
        return Err(error(
            StoryboardErrorKind::Duplicate { what: "run", name: run_name.to_owned() },
            word.span,
        ));
    }
    arguments.finish()?;
    let mut model = None;
    let mut tokenizer = None;
    let mut run = RunSpec {
        name: run_name.to_owned(),
        model: PathBuf::new(),
        tokenizer: PathBuf::new(),
        prompt: String::new(),
        tokens: 8,
        window: RunWindow { width: 64, keep: 32 },
        page: PageCells { columns: 32, rows: 4 },
        cycles: Cycles::ONE,
        policy: RUN_POLICY.to_owned(),
        drawing: None,
    };
    let mut seen: Vec<&str> = Vec::new();
    for (line, end) in directives(entry)? {
        let directive = &line[0];
        let mut arguments = Arguments::new(&line[1..], end);
        let known = [
            "model",
            "tokenizer",
            "prompt",
            "tokens",
            "window",
            "page",
            "cycles",
            "policy",
            "draw",
        ];
        let Some(&kind) = known.iter().find(|&&known| known == &*directive.text) else {
            return Err(unknown_directive("run", directive));
        };
        if seen.contains(&kind) {
            return Err(error(StoryboardErrorKind::Repeated(kind), directive.span));
        }
        seen.push(kind);
        match kind {
            "model" => model = Some(file(arguments.word("the checkpoint's file")?)),
            "tokenizer" => tokenizer = Some(file(arguments.word("the tokenizer's file")?)),
            "prompt" => {
                run.prompt =
                    quoted(arguments.word("the prompt")?, "the prompt, quoted")?.to_owned();
            }
            "tokens" => {
                let word = arguments.word("a count of tokens")?;
                run.tokens = count(word)?;
                if !(1..=4096).contains(&run.tokens) {
                    return Err(error(
                        StoryboardErrorKind::OutOfRange {
                            what: "the tokens of a run",
                            range: "from 1 to 4096",
                            found: word.text.to_string(),
                        },
                        word.span,
                    ));
                }
            }
            "window" => {
                const WINDOW: &str = "a window such as 64,32: its width, then the tokens it keeps";
                let word = arguments.word(WINDOW)?;
                let (width, keep) = pair(word, ',', WINDOW)?;
                if keep == 0 || keep >= width {
                    return Err(error(
                        StoryboardErrorKind::OutOfRange {
                            what: "the tokens a window keeps",
                            range: "more than none and fewer than its width",
                            found: word.text.to_string(),
                        },
                        word.span,
                    ));
                }
                run.window = RunWindow { width: u64::from(width), keep: u64::from(keep) };
            }
            "page" => {
                const PAGE: &str = "the cells of a page such as 32x4";
                let word = arguments.word(PAGE)?;
                let (columns, rows) = pair(word, 'x', PAGE)?;
                if !(1..=256).contains(&columns) || !(1..=256).contains(&rows) {
                    return Err(error(
                        StoryboardErrorKind::OutOfRange {
                            what: "the sides of a page",
                            range: "from 1 to 256 cells",
                            found: word.text.to_string(),
                        },
                        word.span,
                    ));
                }
                run.page = PageCells { columns, rows };
            }
            "cycles" => {
                let word = arguments.word("the cycles across a pixel of the display")?;
                let cycles = count(word)?;
                run.cycles = match u32::try_from(cycles).ok().filter(|cycles| *cycles <= 16) {
                    Some(cycles) => Cycles::new(cycles).ok(),
                    None => None,
                }
                .ok_or_else(|| {
                    error(
                        StoryboardErrorKind::OutOfRange {
                            what: "the cycles across a pixel of a run's display",
                            range: "from 1 to 16",
                            found: word.text.to_string(),
                        },
                        word.span,
                    )
                })?;
            }
            "policy" => {
                let word = arguments.word("a policy")?;
                if let Err(problem) = word.text.parse::<lambda_emulate::run::ComponentPolicy>() {
                    return Err(error(
                        StoryboardErrorKind::Unexpected(format!("policy: {problem}")),
                        word.span,
                    ));
                }
                run.policy = word.text.to_string();
            }
            "draw" => {
                let word = arguments.word("a temperature")?;
                let temperature = rate(word)?;
                if !(temperature > 0.0 && temperature <= 16.0) {
                    return Err(error(
                        StoryboardErrorKind::OutOfRange {
                            what: "a temperature",
                            range: "more than 0 and at most 16",
                            found: word.text.to_string(),
                        },
                        word.span,
                    ));
                }
                let seed =
                    if arguments.keyword("seed") { count(arguments.word("a seed")?)? } else { 0 };
                run.drawing = Some(RunDrawing { temperature, seed });
            }
            _ => unreachable!("every known directive is read"),
        }
        arguments.finish()?;
    }
    let head = entry.head().span();
    run.model = model.ok_or_else(|| error(StoryboardErrorKind::Required("model"), head))?;
    run.tokenizer =
        tokenizer.ok_or_else(|| error(StoryboardErrorKind::Required("tokenizer"), head))?;
    Ok(run)
}

/// A file, quoted or bare: `~/` at its start stands for the home
/// directory.
fn file(word: &Word<'_>) -> PathBuf {
    match (word.text.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ => PathBuf::from(&*word.text),
    }
}

/// Two counts with `separator` between them.
/// What an area of a camera's target is written as.
const AREA: &str = "an area such as 10,20,330,200: its left, top, right and bottom";

/// An area of a camera's target, `LEFT,TOP,RIGHT,BOTTOM` in pixels of the
/// picture from the target's top left, its right past its left and its
/// bottom below its top.
fn read_area(word: &Word<'_>) -> Result<PictureBox, StoryboardError> {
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

fn pair(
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

fn read_beat_position(arguments: &mut Arguments<'_, '_>) -> Result<BeatPosition, StoryboardError> {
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

fn read_steps(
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
fn read_colour(word: &Word<'_>, palette: &Palette) -> Result<Rgb, StoryboardError> {
    if word.text.starts_with('#') { colour(word) } else { Ok(Rgb::of_hue(hue(word, palette)?)) }
}

/// A colour as `hue HUE` or `#rrggbb`, the hue by its number or its name
/// in the palette.
fn read_named_colour(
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
fn positive(word: &Word<'_>) -> Result<Seconds, StoryboardError> {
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

fn read_place(arguments: &mut Arguments<'_, '_>) -> Result<Place, StoryboardError> {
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

fn read_style(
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

fn read_mark(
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

/// What a camera directive says, its mark not yet checked.
struct CameraWords {
    at: Seconds,
    target: TargetWords,
    area: Option<PictureBox>,
    fit: Fit,
    margin: f64,
    easing: Easing,
    over: Seconds,
}

/// `at TIME over TIME`: when something starts, within the shot, with
/// where that is written, and how long it takes; `end` is where the
/// directive ends.
fn read_at_over(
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
enum TargetWords {
    Whole,
    Regions(Vec<RunRegion>),
    Mark((String, Span)),
    Display,
}

fn read_camera(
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
