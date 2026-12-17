//! Reading a run: the model, its prompt and how it is shown.

use std::path::PathBuf;

use lambda_library::components::display::interleaved::Cycles;
use lambda_syntax::entries::Entry;

use super::arguments::pair;
use super::{directives, error, unknown_directive};
use crate::storyboard::error::{StoryboardError, StoryboardErrorKind};
use crate::storyboard::model::{PageCells, RunDrawing, RunSpec, RunWindow, Storyboard};
use crate::storyboard::values::{Arguments, count, name, quoted, rate};
use crate::storyboard::words::Word;

/// The policy a run is journaled with unless it says otherwise: every
/// application reduced, the loop that shows the text descended into.
pub(super) const RUN_POLICY: &str =
    "reduce,model_llama_shown=descend,model_llama_drawn_shown=descend";

pub(super) fn read_run(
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
pub(super) fn file(word: &Word<'_>) -> PathBuf {
    match (word.text.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ => PathBuf::from(&*word.text),
    }
}
