//! A run of a model, shown as it reduces.
//!
//! A [`RecordedRun`] is the loop of lambda-emulate's staged evaluator
//! that writes after a prompt in a rolling window and shows its text on a
//! page of an interleaved display, as many cycles a pixel as its spec
//! says: run once, before the film is drawn, under a policy that reduces
//! every application, so that its journal knows the beta-steps each took.
//! What a layer shows of it is made from the journal at any beta-step of
//! the run: the term of the whole run ([`RunTerm`]), the chain of every
//! application it made, bound one after another, the model's weights among
//! them, as the machine has reduced it so far; or the page it shows then
//! ([`RunPage`]), its display's diagram averaged over [`Blocks`] of a
//! cycle's side.
//!
//! The term of a run is far wider than anything else a film shows, and
//! every frame reads it back into a store that only grows; a frame's
//! store is let go once it holds more than [`RunTermOptions::store`] nodes,
//! and the next frame builds the run's term again and reduces it from the
//! start, which costs the beta-steps before that frame once.

mod blocks;
mod files;
mod page;
mod term;

use std::fmt;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use lambda_emulate::TokenId;
use lambda_emulate::integer::{IntegerModel, QuantiseOptions};
use lambda_emulate::llama2c::{BEGINNING, decode_all, read_checkpoint, read_tokenizer, vocabulary};
use lambda_emulate::run::journal::{EntryIndex, HeldTable, Interval, Journal, Sources, Unpacker};
use lambda_emulate::run::pages::{hold_interleaved_show, printable_interleaved};
use lambda_emulate::run::saved::{RunKey, RunKeyBuilder, SavedRun};
use lambda_emulate::run::window::{self, Drawing, PromptTokens, ShownPrompt, WindowOptions};
use lambda_emulate::run::{ComponentPolicy, hold_vocabulary};
use lambda_library::components::control::generate::HeldShow;
use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::components::display::grid::Shape;
use lambda_library::components::display::interleaved::{
    InterleavedPage, InterleavedPageState, InterleavedSink, InterleavedText, Layout,
};
use lambda_library::components::model::llama::components::{HeldSamplingTable, Sample};
use lambda_library::components::model::llama::{HeldModel, LlamaGeneration, LlamaModel};
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::evaluation::HeldName;
use lambda_library::{Encoding, Library, StandardLibrary};
use lambda_term::{NodeLimit, TermId, TermStore};

use super::SourceError;
use crate::storyboard::RunSpec;

pub use self::blocks::{BlockLevel, BlockPlace, Blocks};
use self::files::read_run_file;
pub use self::files::{RunFile, run_file_path};
pub use self::page::{PageNumber, RunPage};
pub use self::term::{RunTerm, RunTermOptions};

/// What making or showing a run was doing when it failed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RunStage {
    /// Reading the checkpoint or the tokenizer.
    Read,
    /// Holding the model, the vocabulary, the page or the table.
    Hold,
    /// The staged run itself.
    Run,
    /// Making a term of the run from its journal.
    Unpack,
    /// Drawing a page.
    Page,
}

impl fmt::Display for RunStage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Read => "reading its files",
            Self::Hold => "holding its constants",
            Self::Run => "running it",
            Self::Unpack => "making its term from the journal",
            Self::Page => "drawing its page",
        })
    }
}

fn failed(stage: RunStage) -> impl Fn(&dyn fmt::Display) -> SourceError {
    move |error| SourceError::Run { stage, message: error.to_string() }
}

/// How a run is recorded.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct RecordOptions<'a> {
    /// A directory of saved runs: the run is read from it if it was saved
    /// there by the same program from the same files and spec, and saved
    /// there once made if it was not.
    pub saved_runs: Option<&'a Path>,
    /// The directory of models a run's files named by relative paths are
    /// under, as [`run_file_path`] says; the current directory if none.
    pub models: Option<&'a Path>,
}

/// What became of a run's saved copy.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum SavedRunUse {
    /// No directory of saved runs was given: the run was made.
    NotAsked,
    /// It was read from the directory.
    Loaded,
    /// It was made: because none was saved, or, as `unreadable` says,
    /// the one saved could not be read; then saved, or not, as `saved`
    /// says.
    Made {
        /// Why the saved copy could not be read, if there was one.
        unreadable: Option<String>,
        /// Where it was saved, or why it could not be.
        saved: Result<PathBuf, String>,
    },
}

impl fmt::Display for SavedRunUse {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAsked => formatter.write_str("made, no directory of saved runs given"),
            Self::Loaded => formatter.write_str("read from its saved copy"),
            Self::Made { unreadable, saved } => {
                formatter.write_str("made")?;
                if let Some(why) = unreadable {
                    write!(formatter, ", its saved copy unreadable ({why})")?;
                }
                match saved {
                    Ok(path) => write!(formatter, ", saved as {}", path.display()),
                    Err(why) => write!(formatter, ", not saved ({why})"),
                }
            }
        }
    }
}

/// A run made once and journaled, which layers show at its beta-steps.
pub struct RecordedRun {
    library: Library,
    model: HeldModel,
    table: Option<HeldSamplingTable>,
    seed: u64,
    show: HeldShow<InterleavedSink>,
    terminal: Rc<InterleavedText>,
    journal: Journal,
    intervals: Vec<Interval>,
    /// The beta-step of the run from which each page is shown, and the
    /// append whose result it is, in order.
    pages: Vec<(u64, EntryIndex)>,
    tokens: Vec<TokenId>,
    text: Vec<u8>,
    saved: SavedRunUse,
}

impl fmt::Debug for RecordedRun {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RecordedRun")
            .field("tokens", &self.tokens.len())
            .field("applications", &self.intervals.len())
            .field("beta_steps", &self.total())
            .finish_non_exhaustive()
    }
}

impl RecordedRun {
    /// Runs `spec`: reads its files, relative paths from the current
    /// directory, holds the model in the standard library, and runs the
    /// loop that shows its text, staged under its policy and journaled.
    ///
    /// # Errors
    ///
    /// Fails if a file is missing, cannot be read or is malformed, if a
    /// constant is too large to hold, or if the run stops.
    pub fn new(spec: &RunSpec) -> Result<Self, SourceError> {
        Self::new_with(spec, RecordOptions::default())
    }

    /// Runs `spec` as [`new`](Self::new) does, its files under the
    /// directory of models `options` gives, or reads the run from the
    /// directory of saved runs it gives, where the same program
    /// saved it from the same files and spec, its paths and name aside;
    /// and saves it there once made. A saved copy that cannot be read, or
    /// a run that cannot be saved, is not an error: the run is made, and
    /// [`saved`](Self::saved) says why.
    ///
    /// # Errors
    ///
    /// Fails as [`new`](Self::new) does.
    pub fn new_with(spec: &RunSpec, options: RecordOptions<'_>) -> Result<Self, SourceError> {
        let read = |file: RunFile, written: &Path| {
            read_run_file((&spec.name, file), written, options.models)
        };
        let model_bytes = read(RunFile::Model, &spec.model)?;
        let tokenizer_bytes = read(RunFile::Tokenizer, &spec.tokenizer)?;
        // The run's key: the files' bytes, every other part of the spec but
        // its name, and the program, whose library and machine make it.
        let key = options.saved_runs.map(|_| {
            let inputs = RunSpec {
                name: String::new(),
                model: PathBuf::new(),
                tokenizer: PathBuf::new(),
                ..spec.clone()
            };
            RunKey::builder()
                .part("model", &model_bytes)
                .part("tokenizer", &tokenizer_bytes)
                .part("spec", format!("{inputs:?}").as_bytes())
                .executable()
                .map(RunKeyBuilder::finish)
                .map_err(|error| format!("the program cannot be read: {error}"))
        });
        let (found, unreadable) = match (options.saved_runs, &key) {
            (Some(directory), Some(Ok(key))) => match SavedRun::load(directory, *key) {
                Ok(found) => (found, None),
                Err(error) => (None, Some(error.to_string())),
            },
            _ => (None, None),
        };
        let checkpoint =
            read_checkpoint(&model_bytes).map_err(|error| failed(RunStage::Read)(&error))?.model;
        let pieces = read_tokenizer(&tokenizer_bytes, checkpoint.shape().vocabulary())
            .map_err(|error| failed(RunStage::Read)(&error))?;
        let vocabulary =
            Rc::new(vocabulary(&pieces).map_err(|error| failed(RunStage::Read)(&error))?);
        let integer = IntegerModel::quantise(&checkpoint, QuantiseOptions::STORIES_260K)
            .map_err(|error| failed(RunStage::Hold)(&error))?;
        let weights = integer.model_weights().map_err(|error| failed(RunStage::Hold)(&error))?;
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let held_vocabulary = hold_vocabulary(
            &mut library,
            HeldName::new("vocabulary"),
            Rc::clone(&vocabulary),
            DEFAULT_NODE_LIMIT,
        )
        .map_err(|error| failed(RunStage::Hold)(&error))?;
        let model = LlamaModel::hold(HeldName::new("model"), Rc::new(weights), library.store_mut());
        let table = match spec.drawing {
            None => None,
            Some(drawing) => {
                let options = TableOptions {
                    temperature: drawing.temperature,
                    logits: integer.options().logits.0,
                    power: TableOptions::DEFAULT.power,
                };
                let table = SamplingTable::exponential(options, LengthLimit::DEFAULT)
                    .map_err(|error| failed(RunStage::Hold)(&error))?;
                let held = Sample::hold(
                    HeldName::new("sampling"),
                    table,
                    library.store_mut(),
                    DEFAULT_NODE_LIMIT,
                )
                .map_err(|error| failed(RunStage::Hold)(&error))?;
                Some(held)
            }
        };
        let seed = spec.drawing.map_or(0, |drawing| drawing.seed);
        let cells = Shape { columns: spec.page.columns, rows: spec.page.rows };
        let terminal = printable_interleaved(cells, spec.cycles)
            .map_err(|error| failed(RunStage::Hold)(&error))?;
        let show = hold_interleaved_show(&mut library, held_vocabulary, &terminal, TERMINAL_NODES)
            .map_err(|error| failed(RunStage::Hold)(&error))?;
        let policy: ComponentPolicy =
            spec.policy.parse().map_err(|error| failed(RunStage::Run)(&error))?;
        let empty = InterleavedPageState::empty(&terminal);
        let prompt = ShownPrompt {
            bytes: spec.prompt.as_bytes(),
            tokens: PromptTokens::Spaced { begin: BEGINNING },
            empty: &empty,
        };
        let window_options = WindowOptions {
            count: spec.tokens,
            end: None,
            width: spec.window.width,
            keep: spec.window.keep,
        };
        let drawing = match &table {
            Some(table) => Drawing::Drawn { table, seed },
            None => Drawing::Greatest,
        };
        let (run, saved) = match found {
            Some(run) => (run, SavedRunUse::Loaded),
            None => {
                let shown = window::shown::<LlamaGeneration, InterleavedSink>(
                    &mut library,
                    (&model, &show),
                    prompt,
                    window_options,
                    drawing,
                    policy,
                    |_| (),
                )
                .map_err(|error| failed(RunStage::Run)(&error))?;
                let run = SavedRun {
                    prompt: shown.prompt,
                    tokens: shown.tokens,
                    steps: shown.steps,
                    journal: shown.journal,
                };
                let saved = match (options.saved_runs, key) {
                    (Some(directory), Some(Ok(key))) => SavedRunUse::Made {
                        unreadable,
                        saved: run.save(directory, key).map_err(|error| error.to_string()),
                    },
                    (Some(_), Some(Err(why))) => SavedRunUse::Made { unreadable, saved: Err(why) },
                    _ => SavedRunUse::NotAsked,
                };
                (run, saved)
            }
        };
        let previous = run.prompt.last().copied();
        let decoded = decode_all(&vocabulary, previous, &run.tokens)
            .map_err(|error| failed(RunStage::Run)(&error))?;
        let text = [spec.prompt.as_bytes(), &decoded].concat();
        let journal = run.journal;
        let intervals = journal.intervals();
        // A page is shown once the append that made it is reduced: from the
        // end of the last application up to it.
        let pages = journal
            .shown()
            .iter()
            .map(|&append| {
                let before = intervals.partition_point(|interval| interval.entry <= append);
                let from = before.checked_sub(1).map_or(0, |last| intervals[last].end);
                (from, append)
            })
            .collect();
        Ok(Self {
            library,
            model,
            table,
            seed,
            show,
            terminal,
            journal,
            intervals,
            pages,
            tokens: run.tokens,
            text,
            saved,
        })
    }

    /// What became of its saved copy.
    #[must_use]
    pub fn saved(&self) -> &SavedRunUse {
        &self.saved
    }

    /// The constants the journal is rebuilt with.
    fn held(&self) -> HeldTable<'_> {
        let drawing = match &self.table {
            Some(table) => Drawing::Drawn { table, seed: self.seed },
            None => Drawing::Greatest,
        };
        let mut held = window::held_table(&self.model, drawing);
        let build = |terminal: &Rc<InterleavedText>, store: &mut TermStore| {
            terminal.term(store, TERMINAL_NODES).map(|term| term.term().term())
        };
        held.show(&self.show, &self.library, build, DEFAULT_NODE_LIMIT);
        held
    }

    /// The beta-steps the run took: the length of its term's reduction.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.intervals.last().map_or(0, |interval| interval.end)
    }

    /// The applications the run reduced, in order, each with the
    /// beta-steps of the run it took.
    #[must_use]
    pub fn intervals(&self) -> &[Interval] {
        &self.intervals
    }

    /// Where the `nth` application of `component`, counted from 1, starts
    /// and ends, in beta-steps of the run, if it made one.
    #[must_use]
    pub fn application(&self, component: &str, nth: u32) -> Option<(u64, u64)> {
        let index = usize::try_from(nth.checked_sub(1)?).ok()?;
        let interval =
            self.intervals.iter().filter(|interval| interval.component == component).nth(index)?;
        Some((interval.start, interval.end))
    }

    /// The tokens it wrote.
    #[must_use]
    pub fn tokens(&self) -> &[TokenId] {
        &self.tokens
    }

    /// The prompt and what it wrote after it.
    #[must_use]
    pub fn text(&self) -> &[u8] {
        &self.text
    }

    /// The layout of the display its text is shown on.
    #[must_use]
    pub fn layout(&self) -> Layout {
        self.terminal.layout()
    }

    /// The page shown after `beta_steps` beta-steps, made in `store`: the
    /// empty page before the first append is reduced, then the result of
    /// the last that is.
    fn page(
        &self,
        beta_steps: u64,
        unpacker: &mut Unpacker,
        store: &mut TermStore,
    ) -> Result<TermId, SourceError> {
        let shown = self.pages.partition_point(|&(from, _)| from <= beta_steps);
        let Some(&(_, append)) = shown.checked_sub(1).map(|last| &self.pages[last]) else {
            let empty = InterleavedPageState::empty(&self.terminal);
            return Ok(InterleavedPage::encode(&empty, store).term());
        };
        let value = self.journal.entry(append).result.ok_or_else(|| SourceError::Run {
            stage: RunStage::Page,
            message: "an append the run showed gave nothing".to_owned(),
        })?;
        let held = self.held();
        let sources = Sources { journal: &self.journal, library: &self.library, held: &held };
        unpacker.value_term(sources, value, store).map_err(|error| failed(RunStage::Unpack)(&error))
    }
}

/// The most nodes the terminal of a run's display may take: on a page of
/// the film's size, a million or two, most of them its rods.
const TERMINAL_NODES: NodeLimit = NodeLimit::nodes(50_000_000);
