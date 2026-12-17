//! What a layer shows: its source, and the engine that reduces it.

use lambda_reduce::{CopiedValues, Strategy};

use super::{LayerParts, Reading, once};
use crate::storyboard::error::{StoryboardError, StoryboardErrorKind};
use crate::storyboard::model::{Engine, LayerIndex, RunIndex, RunView, SourceSpec};
use crate::storyboard::read::{error, unknown_directive};
use crate::storyboard::values::{Arguments, bare, count, name, quoted};
use crate::storyboard::words::Word;

/// `source term "TERM"`, `source exhibit NAME`, `source run NAME`,
/// `source page NAME` or `source same SHOT/NAME`.
pub(super) fn source(
    reading: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    once(parts.source.is_some(), "source", line[0].span)?;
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
        "exhibit" => exhibit(arguments)?,
        view @ ("run" | "page") => run(reading, arguments, view)?,
        "same" => same(reading, arguments)?,
        _ => return Err(unknown_directive("source", kind)),
    };
    parts.source = Some((source, line[0].span));
    Ok(())
}

/// The exhibit a source names, which is there.
fn exhibit(arguments: &mut Arguments<'_, '_>) -> Result<SourceSpec, StoryboardError> {
    let word = arguments.word("the name of an exhibit")?;
    let exhibit = name(word, "the name of an exhibit")?;
    if crate::source::exhibit::exhibit(exhibit).is_none() {
        return Err(error(
            StoryboardErrorKind::Undefined { what: "exhibit", name: exhibit.to_owned() },
            word.span,
        ));
    }
    Ok(SourceSpec::Exhibit {
        name: exhibit.to_owned(),
        engine: Engine::Machine(CopiedValues::DEFAULT),
    })
}

/// The run a source names, defined before it, as `view` shows it: its
/// term for `run`, its page for `page`.
fn run(
    reading: &Reading<'_>,
    arguments: &mut Arguments<'_, '_>,
    view: &str,
) -> Result<SourceSpec, StoryboardError> {
    let word = arguments.word("the name of a run")?;
    let run_name = name(word, "the name of a run")?;
    let run = reading.storyboard.runs.iter().position(|run| run.name == run_name);
    let run = run.ok_or_else(|| {
        error(StoryboardErrorKind::Undefined { what: "run", name: run_name.to_owned() }, word.span)
    })?;
    let view = if view == "run" { RunView::Term } else { RunView::Page };
    Ok(SourceSpec::Run { run: RunIndex(run), view })
}

/// The layer, defined before, whose reduction a source shows again.
fn same(
    reading: &Reading<'_>,
    arguments: &mut Arguments<'_, '_>,
) -> Result<SourceSpec, StoryboardError> {
    let word = arguments.word("the layer")?;
    let other = bare(word, "a layer, as shot/name")?;
    let index = reading.storyboard.layers.iter().position(|layer| layer.name == other);
    let index = index.ok_or_else(|| {
        error(StoryboardErrorKind::Undefined { what: "layer", name: other.to_owned() }, word.span)
    })?;
    Ok(SourceSpec::Same(LayerIndex(index)))
}

/// `engine stepper [STRATEGY]`, a strategy that reduces everywhere, or
/// `engine machine [copy-limit NODES]`.
pub(super) fn engine(
    _: &Reading<'_>,
    line: &[Word<'_>],
    arguments: &mut Arguments<'_, '_>,
    parts: &mut LayerParts,
) -> Result<(), StoryboardError> {
    let kind = arguments.word("an engine")?;
    let engine = match bare(kind, "an engine")? {
        "stepper" => {
            let strategy = arguments.optional_name::<Strategy>().unwrap_or(Strategy::NormalOrder);
            if !strategy.reduces_everywhere() {
                return Err(error(
                    StoryboardErrorKind::Expected {
                        expected: "a strategy that reduces everywhere, normal-order or applicative-order",
                        found: strategy.to_string(),
                    },
                    line[2].span,
                ));
            }
            Engine::Stepper(strategy)
        }
        "machine" => Engine::Machine(if arguments.keyword("copy-limit") {
            CopiedValues::up_to(count(arguments.word("a count of nodes")?)?)
        } else {
            CopiedValues::DEFAULT
        }),
        _ => return Err(unknown_directive("engine", kind)),
    };
    parts.engine = Some((engine, line[0].span));
    Ok(())
}
