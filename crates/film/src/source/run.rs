//! A run of a model, shown as it reduces.
//!
//! A [`RecordedRun`] is the loop of lambda-emulate's staged evaluator
//! that writes after a prompt in a rolling window and shows its text on a
//! page of an interleaved display, one cycle a pixel: run once, before the
//! film is drawn, under a policy that reduces every application, so that
//! its journal knows the beta-steps each took. What a layer shows of it is
//! made from the journal at any beta-step of the run: the term of the whole
//! run ([`RunTerm`]), the chain of every application it made, bound one
//! after another, the model's weights among them, as the machine has
//! reduced it so far; or the page it shows then ([`RunPage`]), its
//! display's diagram averaged over blocks of a pixel's side.
//!
//! The term of a run is far wider than anything else a film shows, and
//! every frame reads it back into a store that only grows; a frame's
//! store is let go once it holds more than [`RunTermOptions::store`] nodes,
//! and the next frame builds the run's term again and reduces it from the
//! start, which costs the beta-steps before that frame once.

use std::collections::HashSet;
use std::fmt;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use lambda_diagram::{Column, Layouter, PixelLimit, Row, Style};
use lambda_emulate::TokenId;
use lambda_emulate::integer::{IntegerModel, QuantiseOptions};
use lambda_emulate::llama2c::{BEGINNING, decode_all, read_checkpoint, read_tokenizer, vocabulary};
use lambda_emulate::run::journal::{
    EntryIndex, HeldTable, Interval, Journal, Part, Role, Sources, Unpacker,
};
use lambda_emulate::run::pages::{hold_interleaved_show, printable_interleaved};
use lambda_emulate::run::saved::{RunKey, RunKeyBuilder, SavedRun};
use lambda_emulate::run::window::{self, Drawing, PromptTokens, ShownPrompt, WindowOptions};
use lambda_emulate::run::{ComponentPolicy, hold_vocabulary};
use lambda_library::components::control::generate::HeldShow;
use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::components::display::grid::Shape;
use lambda_library::components::display::interleaved::{
    InterleavedPage, InterleavedPageState, InterleavedSink, InterleavedText, Layout,
    OFF_BRIGHTNESS, ON_BRIGHTNESS,
};
use lambda_library::components::model::llama::components::{HeldSamplingTable, Sample};
use lambda_library::components::model::llama::{HeldModel, LlamaGeneration, LlamaModel};
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::evaluation::HeldName;
use lambda_library::{Encoding, Library, StandardLibrary};
use lambda_reduce::MachineOptions;
use lambda_term::{Node, NodeLimit, TermId, TermStore};

use super::SourceError;
use crate::storyboard::{RunRegion, RunSpec};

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
    /// Runs `spec`: reads its files, holds the model in the standard
    /// library, and runs the loop that shows its text, staged under its
    /// policy and journaled.
    ///
    /// # Errors
    ///
    /// Fails if a file cannot be read or is malformed, if a constant is too
    /// large to hold, or if the run stops.
    pub fn new(spec: &RunSpec) -> Result<Self, SourceError> {
        Self::new_with(spec, RecordOptions::default())
    }

    /// Runs `spec` as [`new`](Self::new) does, or reads the run from the
    /// directory of saved runs `options` gives, where the same program
    /// saved it from the same files and spec, its paths and name aside;
    /// and saves it there once made. A saved copy that cannot be read, or
    /// a run that cannot be saved, is not an error: the run is made, and
    /// [`saved`](Self::saved) says why.
    ///
    /// # Errors
    ///
    /// Fails as [`new`](Self::new) does.
    pub fn new_with(spec: &RunSpec, options: RecordOptions<'_>) -> Result<Self, SourceError> {
        let read = |path: &Path| {
            std::fs::read(path).map_err(|error| SourceError::Run {
                stage: RunStage::Read,
                message: format!("{}: {error}", path.display()),
            })
        };
        let (model_bytes, tokenizer_bytes) = (read(&spec.model)?, read(&spec.tokenizer)?);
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

/// How the term of a run is read back at a frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RunTermOptions {
    /// The most nodes a frame's term may take.
    pub nodes: NodeLimit,
    /// The nodes past which the store of the frames is let go and the
    /// run's term made again in a new one.
    pub store: usize,
}

impl RunTermOptions {
    /// Fifty million nodes a frame, a store let go past a hundred and
    /// twenty million, some seven gigabytes.
    pub const DEFAULT: Self = Self { nodes: NodeLimit::nodes(50_000_000), store: 120_000_000 };
}

/// The fewest distinct nodes a value of a run has for
/// [`RunTerm::current_arguments`] to give it.
pub const MARKED_NODES: usize = 64;

/// Whether `term` of `store` has `nodes` distinct nodes at least, counted
/// no further than that.
fn has_nodes(store: &TermStore, term: TermId, nodes: usize) -> bool {
    let mut seen = HashSet::new();
    let mut stack = vec![term];
    while let Some(term) = stack.pop() {
        if !seen.insert(term) {
            continue;
        }
        if seen.len() >= nodes {
            return true;
        }
        match store.node(term) {
            Node::Var(_) => {}
            Node::Abs(body) => stack.push(body),
            Node::App(function, argument) => stack.extend([function, argument]),
        }
    }
    false
}

/// The term of a run at its beta-steps, read back as the machine's shared
/// form, forward only.
pub struct RunTerm {
    run: Rc<RecordedRun>,
    unpacker: Unpacker,
    store: TermStore,
    options: RunTermOptions,
    reached: Option<(u64, TermId)>,
    nodes: u64,
    /// The model's term in the store, once looked for.
    model: Option<Option<TermId>>,
    /// The values of the application last asked for, with the beta-steps
    /// its reduction spans, kept while the store holds their terms: the
    /// same terms at every beta-step of it.
    arguments: Option<(Range<u64>, Vec<TermId>)>,
}

impl fmt::Debug for RunTerm {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RunTerm")
            .field("run", &self.run)
            .field("reached", &self.reached.map(|(beta_steps, _)| beta_steps))
            .finish_non_exhaustive()
    }
}

impl RunTerm {
    /// The term of `run`, at its start.
    ///
    /// # Errors
    ///
    /// Fails if the run's term cannot be made from its journal.
    pub fn new(run: Rc<RecordedRun>, options: RunTermOptions) -> Result<Self, SourceError> {
        let mut term = Self {
            run,
            unpacker: Unpacker::new(MachineOptions::DEFAULT),
            store: TermStore::new(),
            options,
            reached: None,
            nodes: 0,
            model: None,
            arguments: None,
        };
        term.reach(0)?;
        Ok(term)
    }

    /// The store the term is in.
    #[must_use]
    pub fn store(&self) -> &TermStore {
        &self.store
    }

    /// Takes the run's term to `beta_steps` beta-steps of the run, or to its
    /// normal form if it has fewer.
    ///
    /// # Errors
    ///
    /// Fails if the term cannot be made from the journal or reduced.
    pub fn reach(&mut self, beta_steps: u64) -> Result<(), SourceError> {
        let beta_steps = beta_steps.min(self.run.total());
        if self.reached.is_some_and(|(reached, _)| reached == beta_steps) {
            return Ok(());
        }
        if self.store.len() > self.options.store {
            self.store = TermStore::new();
            self.model = None;
            self.arguments = None;
        }
        let run = &*self.run;
        let held = run.held();
        let sources = Sources { journal: &run.journal, library: &run.library, held: &held };
        let reached = self
            .unpacker
            .run_term_at(sources, beta_steps, &mut self.store, self.options.nodes)
            .map_err(|error| failed(RunStage::Unpack)(&error))?;
        self.reached = Some((beta_steps, reached.term));
        self.nodes = reached.nodes;
        Ok(())
    }

    /// The beta-steps of the run.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.run.total()
    }

    /// The run.
    #[must_use]
    pub fn run(&self) -> &RecordedRun {
        &self.run
    }

    /// The nodes reading back the term reached last took.
    #[must_use]
    pub const fn nodes(&self) -> u64 {
        self.nodes
    }

    /// The values the application the run is reducing at the beta-step
    /// reached last takes, as terms of its store, each once: what it is
    /// given or an earlier application made, not the constants it reads,
    /// such as the model, which its region shows. None once it has reduced
    /// them all. A value of fewer than `MARKED_NODES` distinct nodes,
    /// such as a truth value or a small number, is left out: the store
    /// shares it with every other place it occurs in the run's term, so it
    /// is no one part of the term.
    ///
    /// # Errors
    ///
    /// Fails if an argument's term cannot be made from the journal.
    pub fn current_arguments(&mut self) -> Result<Vec<TermId>, SourceError> {
        let Some((beta_steps, _)) = self.reached else { return Ok(Vec::new()) };
        if let Some((span, terms)) = &self.arguments
            && span.contains(&beta_steps)
        {
            return Ok(terms.clone());
        }
        let run = &*self.run;
        let held = run.held();
        let sources = Sources { journal: &run.journal, library: &run.library, held: &held };
        let tracked = self
            .unpacker
            .tracked_at(sources, beta_steps, &mut self.store)
            .map_err(|error| failed(RunStage::Unpack)(&error))?;
        let mut terms: Vec<TermId> = Vec::new();
        for part in tracked.arguments {
            let value = matches!(part.role, Role::Value | Role::Prepared(_));
            if value
                && !terms.contains(&part.term)
                && has_nodes(&self.store, part.term, MARKED_NODES)
            {
                terms.push(part.term);
            }
        }
        // The application is the first that ends after the beta-steps, and
        // stays so until it ends.
        let span = tracked.interval.map_or(beta_steps..beta_steps + 1, |interval| {
            beta_steps.min(interval.start)..interval.end
        });
        self.arguments = Some((span, terms.clone()));
        Ok(terms)
    }

    /// Every constant and row of one that the run's term binds, once
    /// each, in the order the run first read it, as terms of its store.
    ///
    /// # Errors
    ///
    /// Fails if a constant's term cannot be made.
    pub fn constants(&mut self) -> Result<Vec<Part>, SourceError> {
        let run = &*self.run;
        let held = run.held();
        let sources = Sources { journal: &run.journal, library: &run.library, held: &held };
        self.unpacker
            .constants(sources, &mut self.store)
            .map_err(|error| failed(RunStage::Unpack)(&error))
    }

    /// The regions of the term reached last, each a subterm: the parts of
    /// the model it binds, its embedding, each layer's matrices and the
    /// rest, and the applications it binds that are of a kind of
    /// component a region names.
    ///
    /// # Errors
    ///
    /// Fails if the model's term cannot be made.
    pub fn regions(&mut self) -> Result<Vec<(RunRegion, TermId)>, SourceError> {
        if self.model.is_none() {
            let constants = self.constants()?;
            let model = constants
                .into_iter()
                .find(|part| matches!(&part.role, Role::Constant(name) if name.as_str() == MODEL));
            self.model = Some(model.map(|part| part.term));
        }
        let store = &self.store;
        let mut regions = Vec::new();
        if let Some(Some(model)) = self.model {
            model_regions(store, model, &mut regions);
        }
        let components: Vec<&str> =
            self.run.intervals().iter().map(|interval| interval.component).collect();
        regions.extend(chain_regions(store, self.current(), &components));
        // A part of fewer than `MARKED_NODES` distinct nodes is shared
        // with every other place it occurs in the term, so it is no one
        // part of it, as `current_arguments` says.
        regions.retain(|&(_, term)| has_nodes(store, term, MARKED_NODES));
        Ok(regions)
    }

    /// The term the library defines as `name`, made in the store, if the
    /// library defines it: where the run's term holds it whole, it is this
    /// subterm.
    pub fn definition(&mut self, name: &str) -> Option<TermId> {
        let library = &self.run.library;
        let term = library.lookup(name)?;
        Some(self.store.import(library.store(), term))
    }

    /// The names the library defines, in the order it made them.
    #[must_use]
    pub fn definition_names(&self) -> Vec<String> {
        self.run.library.definitions().iter().map(|definition| definition.name.clone()).collect()
    }

    /// The term reached last.
    #[must_use]
    pub fn current(&self) -> TermId {
        self.reached.expect("made at the start").1
    }

    /// The display of the page shown at the beta-steps reached last, made
    /// in the store: where the term holds that page whole, this subterm.
    ///
    /// # Errors
    ///
    /// Fails if the page cannot be made from the journal.
    pub fn display(&mut self) -> Result<TermId, SourceError> {
        let (beta_steps, _) = self.reached.expect("made at the start");
        let page = self.run.page(beta_steps, &mut self.unpacker, &mut self.store)?;
        InterleavedPage::display(&self.store, page).map_err(|error| failed(RunStage::Page)(&error))
    }
}

/// How a block of a page's display is lit, as whole counts of the pixels
/// of its diagram: those it lights, of all it has, and those the block of
/// an unlit pixel of the display lights and a lit one's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BlockLevel {
    /// The pixels it lights.
    pub lit: u128,
    /// The pixels it has.
    pub area: u128,
    /// The pixels the block of an unlit pixel lights, `K₀`.
    pub off: u128,
    /// The pixels the block of a lit pixel lights, `K₁`.
    pub on: u128,
}

impl BlockLevel {
    /// The share of its pixels it lights.
    #[must_use]
    pub fn density(self) -> f64 {
        #[expect(clippy::cast_precision_loss, reason = "a share to show")]
        let (lit, area) = (self.lit as f64, self.area as f64);
        lit / area
    }

    /// How bright the display's fixed calibration shows it, from 0 to 1,
    /// as the library does: an unlit pixel's block at three eighths, a lit
    /// one's at five eighths, never black or white, and every other count
    /// in proportion, `clip(3/8 + (n − K₀)/(K₁ − K₀)/4, 0, 1)`.
    #[must_use]
    pub fn calibrated(self) -> f64 {
        #[expect(clippy::cast_precision_loss, reason = "a brightness to show")]
        let (lit, off, on) = (self.lit as f64, self.off as f64, self.on as f64);
        let steps = (lit - off) / (on - off);
        (OFF_BRIGHTNESS + steps * (ON_BRIGHTNESS - OFF_BRIGHTNESS)).clamp(0.0, 1.0)
    }

    /// How bright it shows at full contrast, from 0 to 1: an unlit pixel's
    /// block black, a lit one's at full, every other count in proportion,
    /// `clip((n − K₀)/(K₁ − K₀), 0, 1)`.
    #[must_use]
    pub fn full(self) -> f64 {
        #[expect(clippy::cast_precision_loss, reason = "a brightness to show")]
        let (lit, off, on) = (self.lit as f64, self.off as f64, self.on as f64);
        ((lit - off) / (on - off)).clamp(0.0, 1.0)
    }

    /// Whether it shows a lit pixel: it lights more than halfway from the
    /// count of an unlit pixel's block to a lit one's.
    #[must_use]
    pub const fn is_lit(self) -> bool {
        2 * self.lit > self.off + self.on
    }
}

/// A display's diagram averaged over blocks of a cycle's side: counted on
/// the graph by the display's own averaging frame, whose blocks start
/// where the grid does, so that each block of the grid lies inside one
/// pixel of the display and holds exactly that pixel's count of lit
/// pixels. The blocks around the grid, above it the line of its binder,
/// beside and below it the ends of its rods and its links, are kept apart.
#[derive(Clone, PartialEq, Debug)]
pub struct Blocks {
    /// The grid's blocks across and down: the display's pixels, times its
    /// cycles a pixel.
    pub shape: Shape,
    /// The side of a block, in pixels of the diagram.
    pub side: u32,
    /// Every block of the grid, row after row.
    pub levels: Vec<BlockLevel>,
    /// The blocks of the whole diagram across and down, the grid's among
    /// them, its first block the first of theirs across and `above` of
    /// them down.
    pub whole: Shape,
    /// The rows of blocks above the grid's first.
    pub above: u32,
    /// Every block of the whole diagram, row after row.
    pub diagram: Vec<BlockLevel>,
    /// Where the diagram lies, in pixels of the diagram from the grid's
    /// top left: its left, top, right and bottom edges.
    pub bounds: (f64, f64, f64, f64),
}

impl Blocks {
    /// The blocks of `display`, a display of `layout` in `store`, counted
    /// by `layouter`.
    ///
    /// # Errors
    ///
    /// Fails if `display` cannot be laid out.
    pub fn of(
        layouter: &mut Layouter,
        store: &TermStore,
        display: TermId,
        layout: Layout,
    ) -> Result<Self, lambda_diagram::Error> {
        let side = layout.calibration_side();
        let frame = layout.averaging(side);
        let coverages = layouter.frame_coverage(store, display, frame, PixelLimit::UNLIMITED)?;
        // The rows of blocks above the grid's first hold the line of its
        // binder.
        let origin = layout.display_origin().row.get();
        let above = origin.div_ceil(side.get());
        let grid = layout.display_dimensions();
        let shape =
            Shape { columns: grid.width.get() / side.get(), rows: grid.height.get() / side.get() };
        let whole =
            Shape { columns: frame.dimensions.width.get(), rows: frame.dimensions.height.get() };
        let (off, on) = (layout.block_density(false), layout.block_density(true));
        let level = |column: u32, row: u32| {
            let coverage = coverages
                .get(Column::new(column), Row::new(row))
                .expect("the frame covers the diagram");
            BlockLevel {
                lit: coverage.lit(),
                area: coverage.area(),
                off: u128::from(off.lit),
                on: u128::from(on.lit),
            }
        };
        let every = |shape: Shape| {
            (0..shape.rows).flat_map(move |row| (0..shape.columns).map(move |column| (column, row)))
        };
        let levels = every(shape).map(|(column, row)| level(column, above + row)).collect();
        let diagram = every(whole).map(|(column, row)| level(column, row)).collect();
        let dimensions = layout.dimensions();
        let bounds = (
            0.0,
            -f64::from(origin),
            f64::from(dimensions.width.get()),
            f64::from(dimensions.height.get()) - f64::from(origin),
        );
        Ok(Self { shape, side: side.get(), levels, whole, above, diagram, bounds })
    }

    /// How wide and high the grid is, in pixels of the diagram.
    #[must_use]
    pub fn size(&self) -> (f64, f64) {
        let side = f64::from(self.side);
        (f64::from(self.shape.columns) * side, f64::from(self.shape.rows) * side)
    }

    /// Every block of the whole diagram: where it lies against the grid,
    /// and its box in pixels of the diagram from the grid's top left, cut
    /// to the diagram, with how it is lit.
    pub fn boxes(&self) -> impl Iterator<Item = (BlockPlace, (f64, f64, f64, f64), BlockLevel)> {
        let side = f64::from(self.side);
        let (left, top, right, bottom) = self.bounds;
        self.diagram.iter().enumerate().map(move |(index, &level)| {
            let index = u32::try_from(index).expect("a diagram's blocks");
            let (column, row) = (index % self.whole.columns, index / self.whole.columns);
            let place = match row.checked_sub(self.above) {
                _ if column >= self.shape.columns => BlockPlace::Around,
                None => BlockPlace::Around,
                Some(row) if row < self.shape.rows => {
                    BlockPlace::Grid((row * self.shape.columns + column) as usize)
                }
                Some(_) => BlockPlace::Below,
            };
            let (x, y) =
                (f64::from(column) * side, (f64::from(row) - f64::from(self.above)) * side);
            let cut = (x.max(left), y.max(top), (x + side).min(right), (y + side).min(bottom));
            (place, cut, level)
        })
    }
}

/// Where a block of a display's diagram lies against the display's grid.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlockPlace {
    /// On the grid: its place among the grid's blocks, row after row.
    Grid(usize),
    /// Below the grid, under its columns: the band of the diagram beneath
    /// its pixels.
    Below,
    /// Above the grid, where the line of its binder runs, or to its right.
    Around,
}

/// A page of a run: the empty page is 0, and each append shown makes the
/// next.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct PageNumber(pub u32);

impl PageNumber {
    /// Its place among the pages.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// For each pixel of a display of `shape`, row after row, the page that
/// lit it, on page `page`, which lights `lit`, after a page that lit
/// `previous` on the pages it gives: a pixel lit before keeps its page, if
/// it has moved up the rows of text that the display has scrolled by, of
/// `pitch` pixel rows each, and a pixel lit for the first time is this
/// page's. The scroll is the least by which every pixel lit before and
/// still on the display is lit again; text is only added.
fn writers_after(
    previous: (&[bool], &[PageNumber]),
    lit: &[bool],
    (shape, pitch): (Shape, u32),
    page: PageNumber,
) -> Vec<PageNumber> {
    let (before, written) = previous;
    let columns = shape.columns as usize;
    let rows = shape.rows as usize;
    let pitch = (pitch as usize).max(1);
    let kept = |shift: usize| {
        (shift..rows).all(|y| {
            (0..columns).all(|x| !before[y * columns + x] || lit[(y - shift) * columns + x])
        })
    };
    let shift = (0..=rows / pitch).map(|scrolled| scrolled * pitch).find(|&shift| kept(shift));
    let shift = shift.unwrap_or(0);
    (0..rows * columns)
        .map(|at| {
            if !lit[at] {
                return PageNumber::default();
            }
            let from = at + shift * columns;
            if from < rows * columns && before[from] { written[from] } else { page }
        })
        .collect()
}

/// The page a run shows at its beta-steps: the empty page before the
/// first, then the result of every append once it is reduced, each with
/// its display's blocks.
pub struct RunPage {
    run: Rc<RecordedRun>,
    unpacker: Unpacker,
    layouter: Layouter,
    store: TermStore,
    /// The empty page's term and blocks, then every page's, once made.
    pages: Vec<Option<(TermId, Blocks)>>,
    /// For each page, once known, the page that lit each block of its
    /// display, as [`RunPage::writers`] gives them.
    writers: Vec<Option<Vec<PageNumber>>>,
    current: usize,
}

impl fmt::Debug for RunPage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RunPage")
            .field("run", &self.run)
            .field("current", &self.current)
            .finish_non_exhaustive()
    }
}

impl RunPage {
    /// The pages of `run`, at its start.
    ///
    /// # Errors
    ///
    /// Fails if the empty page's display cannot be averaged.
    pub fn new(run: Rc<RecordedRun>) -> Result<Self, SourceError> {
        let mut store = TermStore::new();
        let empty = InterleavedPageState::empty(&run.terminal);
        let empty = InterleavedPage::encode(&empty, &mut store).term();
        let mut layouter = Layouter::new(Style::Standard);
        let blocks = page_blocks(&mut layouter, &store, empty, run.layout())?;
        let mut pages = vec![Some((empty, blocks))];
        pages.resize(run.pages.len() + 1, None);
        let writers = vec![None; pages.len()];
        let unpacker = Unpacker::new(MachineOptions::DEFAULT);
        Ok(Self { run, unpacker, layouter, store, pages, writers, current: 0 })
    }

    /// The store the pages' terms are in.
    #[must_use]
    pub fn store(&self) -> &TermStore {
        &self.store
    }

    /// Makes the page shown after `beta_steps` beta-steps of the run.
    ///
    /// # Errors
    ///
    /// Fails if the page cannot be made from the journal or its display
    /// averaged.
    pub fn reach(&mut self, beta_steps: u64) -> Result<(), SourceError> {
        self.current = self.page_at(beta_steps).index();
        self.make(self.current)
    }

    /// Makes page `page`, if it is not made.
    fn make(&mut self, page: usize) -> Result<(), SourceError> {
        if self.pages[page].is_some() {
            return Ok(());
        }
        let run = &*self.run;
        // A page is shown from the beta-steps at which its append ends.
        let beta_steps = page.checked_sub(1).map_or(0, |append| run.pages[append].0);
        let term = run.page(beta_steps, &mut self.unpacker, &mut self.store)?;
        let blocks = page_blocks(&mut self.layouter, &self.store, term, run.layout())?;
        self.pages[page] = Some((term, blocks));
        Ok(())
    }

    /// The page shown after `beta_steps` beta-steps of the run.
    #[must_use]
    pub fn page_at(&self, beta_steps: u64) -> PageNumber {
        let shown = self.run.pages.partition_point(|&(from, _)| from <= beta_steps);
        PageNumber(u32::try_from(shown).expect("a run's pages are counted in 32 bits"))
    }

    /// For each block of the display of the page shown last, row after
    /// row, the page whose append lit it: text keeps the page that wrote
    /// it as the display scrolls, and a block of an unlit pixel gives the
    /// empty page.
    ///
    /// # Errors
    ///
    /// Fails if a page before it cannot be made from the journal or its
    /// display averaged.
    pub fn writers(&mut self) -> Result<&[PageNumber], SourceError> {
        let lit = |pages: &[Option<(TermId, Blocks)>], page: usize| -> Vec<bool> {
            let (_, blocks) = pages[page].as_ref().expect("made");
            blocks.levels.iter().map(|level| level.is_lit()).collect()
        };
        let known = (0..=self.current).rev().find(|&page| self.writers[page].is_some());
        let first = match known {
            Some(page) => page + 1,
            None => {
                // The empty page lights nothing a page writes.
                self.make(0)?;
                let empty = lit(&self.pages, 0);
                self.writers[0] = Some(vec![PageNumber::default(); empty.len()]);
                1
            }
        };
        for page in first..=self.current {
            self.make(page - 1)?;
            self.make(page)?;
            let shape = self.pages[page].as_ref().expect("made").1.shape;
            // A row of text is as many rows of blocks as of pixels, times
            // the blocks a pixel has down.
            let pitch = self.run.terminal.line() * shape.rows / self.run.layout().shape().rows;
            let before = lit(&self.pages, page - 1);
            let now = lit(&self.pages, page);
            let written = self.writers[page - 1].as_deref().expect("known");
            let number = PageNumber(u32::try_from(page).expect("counted in 32 bits"));
            let writers = writers_after((&before, written), &now, (shape, pitch), number);
            self.writers[page] = Some(writers);
        }
        Ok(self.writers[self.current].as_deref().expect("known"))
    }

    /// The run.
    #[must_use]
    pub fn run(&self) -> &RecordedRun {
        &self.run
    }

    /// The page shown last, its term and its display's blocks.
    #[must_use]
    pub fn current(&self) -> (TermId, &Blocks) {
        let (term, blocks) = self.pages[self.current].as_ref().expect("made when reached");
        (*term, blocks)
    }

    /// The beta-steps of the run.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.run.total()
    }
}

/// The blocks of the display of `page`, a page of `layout` in `store`,
/// counted by `layouter`.
fn page_blocks(
    layouter: &mut Layouter,
    store: &TermStore,
    page: TermId,
    layout: Layout,
) -> Result<Blocks, SourceError> {
    let display =
        InterleavedPage::display(store, page).map_err(|error| failed(RunStage::Page)(&error))?;
    Blocks::of(layouter, store, display, layout).map_err(|error| failed(RunStage::Page)(&error))
}

/// The name the run holds the model by.
const MODEL: &str = "model";

/// The fields of the record `term`: its arguments, if it is `binders`
/// binders and then a variable applied to them.
fn record(store: &TermStore, term: TermId, binders: usize) -> Option<Vec<TermId>> {
    let mut inner = term;
    for _ in 0..binders {
        let Node::Abs(body) = store.node(inner) else { return None };
        inner = body;
    }
    let mut fields = Vec::new();
    while let Node::App(function, argument) = store.node(inner) {
        fields.push(argument);
        inner = function;
    }
    fields.reverse();
    matches!(store.node(inner), Node::Var(_)).then_some(fields)
}

/// The regions of the model's term: its embedding, the matrices of each
/// layer on its list, its classifier and the rest. A model of another
/// shape gives what of it matches.
fn model_regions(store: &TermStore, model: TermId, regions: &mut Vec<(RunRegion, TermId)>) {
    /// The matrices of a layer: four of attention, then three of the
    /// feed-forward network.
    const MATRICES: usize = 7;
    const ATTENTION: usize = 4;
    let Some(fields) = record(store, model, 1) else { return };
    for (index, &field) in fields.iter().enumerate() {
        match index {
            0 => regions.push((RunRegion::Embedding, field)),
            1 => {
                // A list: a cell of two binders, the layer and the rest.
                let mut list = field;
                while let Some(cell) = record(store, list, 2)
                    && let [layer, rest] = cell.as_slice()
                {
                    if let Some(matrices) = record(store, *layer, 1)
                        && matrices.len() == MATRICES
                    {
                        for (place, matrix) in matrices.into_iter().enumerate() {
                            let region = if place < ATTENTION {
                                RunRegion::Attention
                            } else {
                                RunRegion::Mlp
                            };
                            regions.push((region, matrix));
                        }
                    }
                    list = *rest;
                }
            }
            2 => regions.push((RunRegion::Classifier, field)),
            _ => regions.push((RunRegion::Tables, field)),
        }
    }
}

/// The regions of the applications of the chain `term` whose components,
/// in the order of their intervals, are `components`: the chain binds its
/// roots one after another, and its body is the tuple of the
/// applications. An application already bound to a root is the variable
/// of that root in the tuple, and its region is the root's term, which the
/// chain binds: not the variable, whose every occurrence in the term a mark
/// on it would take.
fn chain_regions(store: &TermStore, term: TermId, components: &[&str]) -> Vec<(RunRegion, TermId)> {
    let mut body = term;
    let mut roots = Vec::new();
    while let Node::App(function, root) = store.node(body) {
        let Node::Abs(inner) = store.node(function) else { break };
        roots.push(root);
        body = inner;
    }
    let Some(applications) = record(store, body, 1) else { return Vec::new() };
    if applications.len() != components.len() {
        return Vec::new();
    }
    let mut regions = Vec::new();
    for (application, component) in applications.into_iter().zip(components) {
        let Some(region) = component_region(component) else { continue };
        let term = match store.node(application) {
            // Under the tuple's own binder, index 1 is the innermost root.
            Node::Var(index) => {
                let outward = index.get() as usize;
                match outward.checked_sub(1).and_then(|out| roots.len().checked_sub(out + 1)) {
                    Some(at) => roots[at],
                    None => continue,
                }
            }
            Node::Abs(_) | Node::App(..) => application,
        };
        regions.push((region, term));
    }
    regions
}

/// The region of an application of the component named `component`.
fn component_region(component: &str) -> Option<RunRegion> {
    if component.starts_with("model_") {
        Some(RunRegion::Step)
    } else if component.starts_with("sample_") {
        Some(RunRegion::Sampling)
    } else if component.starts_with("generate_") {
        Some(RunRegion::Loop)
    } else if component.starts_with("token_") {
        Some(RunRegion::Tokens)
    } else if component.starts_with("display_") {
        Some(RunRegion::Page)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lambda_library::components::display::interleaved::Cycles;

    #[test]
    fn a_display_s_blocks_hold_its_pixels_densities_and_show_them_lit_as_its_bits_are() {
        let terminal = printable_interleaved(Shape { columns: 2, rows: 1 }, Cycles::ONE).unwrap();
        let page = InterleavedPageState::empty(&terminal).appended(&terminal, b"a!").unwrap();
        let mut store = TermStore::new();
        let term = InterleavedPage::encode(&page, &mut store).term();
        let layout = terminal.layout();
        let mut layouter = Layouter::new(Style::Standard);
        let blocks = page_blocks(&mut layouter, &store, term, layout).unwrap();
        // A block a pixel, a cycle's side each.
        assert_eq!(blocks.shape, layout.shape());
        assert_eq!(blocks.side, layout.cycle_side().0);
        let bits = page.bits();
        assert!(bits.bits().iter().any(|&bit| bit) && bits.bits().iter().any(|&bit| !bit));
        for (level, &bit) in blocks.levels.iter().zip(bits.bits()) {
            // Every block holds exactly its pixel's count, and the film
            // shows an unlit pixel's at three eighths and a lit one's at
            // five eighths.
            let density = layout.block_density(bit);
            assert_eq!(
                (level.lit, level.area),
                (u128::from(density.lit), u128::from(density.area)),
                "{bit}"
            );
            assert_eq!(level.calibrated(), if bit { 0.625 } else { 0.375 });
            assert_eq!(level.full(), if bit { 1.0 } else { 0.0 });
            assert_eq!(level.is_lit(), bit);
        }
        // Between and beyond them, the brightness goes on in proportion,
        // and stops at black and at white.
        let level = |lit| BlockLevel { lit, area: 100, off: 40, on: 60 };
        let shown: Vec<f64> =
            [0, 30, 40, 50, 60, 90, 100].map(|lit| level(lit).calibrated()).to_vec();
        assert_eq!(shown, [0.0, 0.25, 0.375, 0.5, 0.625, 1.0, 1.0]);
        // At full contrast, black up to an unlit pixel's count and white
        // from a lit one's.
        let full: Vec<f64> = [0, 30, 40, 50, 60, 90, 100].map(|lit| level(lit).full()).to_vec();
        assert_eq!(full, [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]);
        assert_eq!(blocks.size(), {
            let grid = layout.display_dimensions();
            (f64::from(grid.width.get()), f64::from(grid.height.get()))
        });
        // The whole diagram's blocks hold the grid's, in their places, and
        // those around it, which cover the diagram and are cut to it.
        let grid: Vec<BlockLevel> = blocks
            .boxes()
            .filter_map(|(place, _, level)| match place {
                BlockPlace::Grid(index) => Some((index, level)),
                BlockPlace::Below | BlockPlace::Around => None,
            })
            .enumerate()
            .map(|(order, (index, level))| {
                assert_eq!(order, index);
                level
            })
            .collect();
        assert_eq!(grid, blocks.levels);
        assert!(blocks.diagram.len() > blocks.levels.len());
        let (left, top, right, bottom) = blocks.bounds;
        let dimensions = layout.dimensions();
        assert_eq!(right - left, f64::from(dimensions.width.get()));
        assert_eq!(bottom - top, f64::from(dimensions.height.get()));
        let area: f64 = blocks.boxes().map(|(_, (l, t, r, b), _)| (r - l) * (b - t)).sum();
        assert_eq!(area, (right - left) * (bottom - top));
        // Above the grid, the line of its binder alone: far fainter than
        // an unlit pixel, so shown black; and every block is above the
        // grid or right of it, on it or below it.
        let (place, _, first) = blocks.boxes().next().unwrap();
        assert_eq!(place, BlockPlace::Around);
        assert_eq!((first.calibrated(), first.full()), (0.0, 0.0));
        let count = |wanted: fn(BlockPlace) -> bool| {
            blocks.boxes().filter(|&(place, _, _)| wanted(place)).count()
        };
        let whole = blocks.whole;
        let below = (whole.rows - blocks.above - blocks.shape.rows) * blocks.shape.columns;
        assert_eq!(count(|place| place == BlockPlace::Below), below as usize);
        let around = blocks.above * whole.columns
            + (whole.rows - blocks.above) * (whole.columns - blocks.shape.columns);
        assert_eq!(count(|place| place == BlockPlace::Around), around as usize);
    }

    #[test]
    fn a_display_of_several_cycles_a_pixel_has_as_many_blocks_a_side_each_its_pixel_s() {
        let cycles = Cycles::new(2).unwrap();
        let terminal = printable_interleaved(Shape { columns: 2, rows: 1 }, cycles).unwrap();
        let page = InterleavedPageState::empty(&terminal).appended(&terminal, b"a!").unwrap();
        let mut store = TermStore::new();
        let term = InterleavedPage::encode(&page, &mut store).term();
        let layout = terminal.layout();
        let mut layouter = Layouter::new(Style::Standard);
        let blocks = page_blocks(&mut layouter, &store, term, layout).unwrap();
        // Blocks of a cycle's side, two of them across a pixel and two
        // down, the grid as large as the display's.
        let shape = layout.shape();
        assert_eq!(blocks.side, layout.cycle_side().0);
        assert_eq!(blocks.shape, Shape { columns: 2 * shape.columns, rows: 2 * shape.rows });
        assert_eq!(blocks.size(), {
            let grid = layout.display_dimensions();
            (f64::from(grid.width.get()), f64::from(grid.height.get()))
        });
        // Each holds exactly its pixel's count.
        let bits = page.bits();
        let columns = blocks.shape.columns as usize;
        for (index, level) in blocks.levels.iter().enumerate() {
            let (column, row) = (index % columns, index / columns);
            let bit = bits.bits()[row / 2 * shape.columns as usize + column / 2];
            let density = layout.block_density(bit);
            assert_eq!((level.lit, level.area), (density.lit.into(), density.area.into()));
            assert_eq!(level.is_lit(), bit);
        }
    }

    #[test]
    fn a_pixel_keeps_the_page_that_lit_it_as_the_text_scrolls() {
        // Four columns, two rows of text of two pixel rows each.
        let shape = Shape { columns: 4, rows: 4 };
        let pages = |numbers: [u32; 16]| numbers.map(PageNumber).to_vec();
        let lit = |rows: [&str; 4]| -> Vec<bool> {
            rows.iter().flat_map(|row| row.chars().map(|pixel| pixel == '#')).collect()
        };
        let empty = lit(["....", "....", "....", "...."]);
        let first = lit(["##..", "#...", "....", "...."]);
        let none = pages([0; 16]);
        let written = writers_after((&empty, &none), &first, (shape, 2), PageNumber(1));
        assert_eq!(written, pages([1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
        // The second page writes on the second row of text.
        let second = lit(["##..", "#...", ".#..", "##.."]);
        let written = writers_after((&first, &written), &second, (shape, 2), PageNumber(2));
        assert_eq!(written, pages([1, 1, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 2, 2, 0, 0]));
        // The third scrolls up a row of text and writes on the last.
        let third = lit([".#..", "##..", "..##", "...."]);
        let written = writers_after((&second, &written), &third, (shape, 2), PageNumber(3));
        assert_eq!(written, pages([0, 2, 0, 0, 2, 2, 0, 0, 0, 0, 3, 3, 0, 0, 0, 0]));
    }

    #[test]
    fn a_bound_application_s_region_is_its_root_and_a_small_one_has_none() {
        let mut store = TermStore::new();
        // Church numerals of `n` distinct nodes and more.
        let numeral = |n: usize| format!("(λf x. {}x{})", "f (".repeat(n), ")".repeat(n));
        let (first, second, made) = (numeral(70), numeral(80), numeral(90));
        // Two roots bound one after another, then the tuple of three
        // applications: one made in place, one bound to the inner root,
        // and one too small to be a part of the term of its own.
        let text = format!("(λr1. (λr2. λs. s {made} r2 (λy. y)) {second}) {first}");
        let chain = lambda_syntax::named::parse(&text, &mut store).unwrap();
        let mut term = |text: &str| lambda_syntax::named::parse(text, &mut store).unwrap();
        let (made, second, small) = (term(&made), term(&second), term("λy. y"));
        let steps = ["model_step"; 3];
        let regions = chain_regions(&store, chain, &steps);
        assert_eq!(
            regions,
            [(RunRegion::Step, made), (RunRegion::Step, second), (RunRegion::Step, small)]
        );
        let kept: Vec<TermId> = regions
            .iter()
            .filter(|&&(_, term)| has_nodes(&store, term, MARKED_NODES))
            .map(|&(_, term)| term)
            .collect();
        assert_eq!(kept, [made, second]);
        // A tuple of another length than the intervals' is no chain's.
        assert!(chain_regions(&store, chain, &steps[1..]).is_empty());
    }

    #[test]
    fn a_value_counts_its_distinct_nodes_only_as_far_as_it_needs_to() {
        let mut store = TermStore::new();
        // `λa b. b`, three nodes, and a Church numeral, whose application
        // nodes are each one node, distinct from the others.
        let small = lambda_syntax::named::parse("λa b. b", &mut store).unwrap();
        assert!(has_nodes(&store, small, 3) && !has_nodes(&store, small, 4));
        let mut numeral = store.var(lambda_term::Index::new(0));
        for _ in 0..100 {
            let f = store.var(lambda_term::Index::new(1));
            numeral = store.app(f, numeral);
        }
        let numeral = store.abs(numeral);
        let numeral = store.abs(numeral);
        assert!(has_nodes(&store, numeral, MARKED_NODES));
        // Shared subterms count once: `(λa b. b) (λa b. b)` is four.
        let twice = store.app(small, small);
        assert!(has_nodes(&store, twice, 4) && !has_nodes(&store, twice, 5));
    }
}
