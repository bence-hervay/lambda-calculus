//! Reading a layer: its directives, one after another, into its parts.

use lambda_reduce::{CopiedValues, Strategy};
use lambda_syntax::entries::Entry;

use crate::colour::Rgb;
use crate::storyboard::error::{StoryboardError, StoryboardErrorKind};
use crate::storyboard::model::{
    Average, Beat, BeatPosition, Beats, CameraKey, CameraTarget, Caption, CaptionPosition,
    Contrast, Engine, Fade, Flight, Ground, Layer, LayerIndex, Move, Newest, Outcome, Pace,
    RunIndex, RunRegion, RunView, Said, ShotIndex, SourceSpec, StandsFor, Storyboard, Stretch,
    Tone, Turn,
};
use crate::storyboard::values::{
    Arguments, bare, colour, count, hue, name, named, percent, quoted, seconds, time_range,
};
use crate::storyboard::words::Word;
use crate::time::{Easing, Seconds};
mod parts;

use self::parts::LayerParts;
use super::arguments::{
    positive, read_beat_position, read_colour, read_mark, read_named_colour, read_place,
    read_steps, read_style,
};
use super::camera::{TargetWords, read_at_over, read_camera};
use super::{directives, error, unknown_directive};

pub(super) fn read_layer(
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
    let mut parts = LayerParts::new();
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
    parts.layer(full_name, ShotIndex(shot), entry.head().span(), tempo.easing)
}
