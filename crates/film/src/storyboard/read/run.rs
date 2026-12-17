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

/// A reader of one directive of a run: the arguments after the
/// directive, read into the run.
type Reader = fn(&mut Arguments<'_, '_>, &mut RunSpec) -> Result<(), StoryboardError>;

/// Each directive of a run, said once at most, and its reader.
const READERS: &[(&str, Reader)] = &[
    ("model", model),
    ("tokenizer", tokenizer),
    ("prompt", prompt),
    ("tokens", tokens),
    ("window", window),
    ("page", page),
    ("cycles", cycles),
    ("policy", policy),
    ("draw", draw),
];

/// The directives a run must say.
const REQUIRED: [&str; 2] = ["model", "tokenizer"];

/// The run whose entry is `entry`, its name read from `arguments`: its
/// directives read in turn, each by its reader in `READERS` and said once
/// at most, those in `REQUIRED` said.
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
        let Some(&(kind, reader)) = READERS.iter().find(|(kind, _)| *kind == &*directive.text)
        else {
            return Err(unknown_directive("run", directive));
        };
        if seen.contains(&kind) {
            return Err(error(StoryboardErrorKind::Repeated(kind), directive.span));
        }
        seen.push(kind);
        reader(&mut arguments, &mut run)?;
        arguments.finish()?;
    }
    let head = entry.head().span();
    if let Some(missing) = REQUIRED.into_iter().find(|required| !seen.contains(required)) {
        return Err(error(StoryboardErrorKind::Required(missing), head));
    }
    Ok(run)
}

/// `model FILE`: the model's checkpoint.
fn model(arguments: &mut Arguments<'_, '_>, run: &mut RunSpec) -> Result<(), StoryboardError> {
    run.model = file(arguments.word("the checkpoint's file")?);
    Ok(())
}

/// `tokenizer FILE`: the model's tokenizer.
fn tokenizer(arguments: &mut Arguments<'_, '_>, run: &mut RunSpec) -> Result<(), StoryboardError> {
    run.tokenizer = file(arguments.word("the tokenizer's file")?);
    Ok(())
}

/// `prompt "TEXT"`: what the model goes on from.
fn prompt(arguments: &mut Arguments<'_, '_>, run: &mut RunSpec) -> Result<(), StoryboardError> {
    run.prompt = quoted(arguments.word("the prompt")?, "the prompt, quoted")?.to_owned();
    Ok(())
}

/// `tokens N`: how many tokens it writes, from 1 to 4096.
fn tokens(arguments: &mut Arguments<'_, '_>, run: &mut RunSpec) -> Result<(), StoryboardError> {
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
    Ok(())
}

/// `window WIDTH,KEEP`: the tokens the model sees, and those it keeps
/// when it slides.
fn window(arguments: &mut Arguments<'_, '_>, run: &mut RunSpec) -> Result<(), StoryboardError> {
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
    Ok(())
}

/// `page COLUMNSxROWS`: the cells of the page it writes on.
fn page(arguments: &mut Arguments<'_, '_>, run: &mut RunSpec) -> Result<(), StoryboardError> {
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
    Ok(())
}

/// `cycles N`: the cycles across a pixel of the display, from 1 to 16.
fn cycles(arguments: &mut Arguments<'_, '_>, run: &mut RunSpec) -> Result<(), StoryboardError> {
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
    Ok(())
}

/// `policy POLICY`: how each component's applications are journaled.
fn policy(arguments: &mut Arguments<'_, '_>, run: &mut RunSpec) -> Result<(), StoryboardError> {
    let word = arguments.word("a policy")?;
    if let Err(problem) = word.text.parse::<lambda_emulate::run::ComponentPolicy>() {
        return Err(error(
            StoryboardErrorKind::Unexpected(format!("policy: {problem}")),
            word.span,
        ));
    }
    run.policy = word.text.to_string();
    Ok(())
}

/// `draw TEMPERATURE [seed N]`: tokens drawn at a temperature above 0 and
/// at most 16, rather than the likeliest taken.
fn draw(arguments: &mut Arguments<'_, '_>, run: &mut RunSpec) -> Result<(), StoryboardError> {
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
    let seed = if arguments.keyword("seed") { count(arguments.word("a seed")?)? } else { 0 };
    run.drawing = Some(RunDrawing { temperature, seed });
    Ok(())
}

/// A file, quoted or bare: `~/` at its start stands for the home
/// directory.
pub(super) fn file(word: &Word<'_>) -> PathBuf {
    match (word.text.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ => PathBuf::from(&*word.text),
    }
}
