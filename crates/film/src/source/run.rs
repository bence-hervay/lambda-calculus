//! A run of a model, shown as it reduces.
//!
//! A [`RecordedRun`] is the loop of lambda-emulate's staged evaluator
//! that writes after a prompt in a rolling window and shows its text on a
//! page: run once, before the film is drawn, under a policy that reduces
//! every application, so that its journal knows the beta-steps each took.
//! What a layer shows of it is made from the journal at any beta-step of
//! the run: the term of the whole run ([`RunTerm`]), the chain of every
//! application it made, bound one after another, the model's weights
//! among them, as the machine has reduced it so far; or the page it shows
//! then ([`RunPage`]), drawn from the page's term.
//!
//! The term of a run is far wider than anything else a film shows, and
//! every frame reads it back into a store that only grows; a frame's
//! store is let go once it holds more than [`RunTermOptions::store`] nodes,
//! and the next frame builds the run's term again and reduces it from the
//! start, which costs the beta-steps before that frame once.

use std::collections::HashSet;
use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::path::Path;
use std::rc::Rc;

use lambda_diagram::{Bitmap, Dimensions};
use lambda_emulate::TokenId;
use lambda_emulate::integer::{IntegerModel, QuantiseOptions};
use lambda_emulate::llama2c::{BEGINNING, decode_all, read_checkpoint, read_tokenizer, vocabulary};
use lambda_emulate::run::journal::{
    EntryIndex, HeldTable, Interval, Journal, Part, Role, Sources, Unpacker,
};
use lambda_emulate::run::pages::{hold_page_show, page_screen, printable_layout};
use lambda_emulate::run::window::{self, Drawing, PromptTokens, ShownPrompt, WindowOptions};
use lambda_emulate::run::{ComponentPolicy, hold_vocabulary};
use lambda_library::components::control::generate::{HeldShow, PageSink};
use lambda_library::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
use lambda_library::components::display::grid::{Shape, cell_side};
use lambda_library::components::display::text::{Page, PageState, TextLayout};
use lambda_library::components::model::llama::components::{HeldSamplingTable, Sample};
use lambda_library::components::model::llama::{HeldModel, LlamaGeneration, LlamaModel};
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_library::evaluation::HeldName;
use lambda_library::{Encoding, Library, StandardLibrary};
use lambda_reduce::MachineOptions;
use lambda_term::{Node, NodeLimit, TermId, TermStore};

use super::{Ribbon, SourceError};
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

/// A run made once and journaled, which layers show at its beta-steps.
pub struct RecordedRun {
    library: Library,
    model: HeldModel,
    table: Option<HeldSamplingTable>,
    seed: u64,
    show: HeldShow<PageSink>,
    layout: Rc<TextLayout>,
    journal: Journal,
    intervals: Vec<Interval>,
    /// The beta-step of the run from which each page is shown, and the
    /// append whose result it is, in order.
    pages: Vec<(u64, EntryIndex)>,
    tokens: Vec<TokenId>,
    text: Vec<u8>,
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
        let read = |path: &Path| {
            std::fs::read(path).map_err(|error| SourceError::Run {
                stage: RunStage::Read,
                message: format!("{}: {error}", path.display()),
            })
        };
        let checkpoint = read_checkpoint(&read(&spec.model)?)
            .map_err(|error| failed(RunStage::Read)(&error))?
            .model;
        let pieces = read_tokenizer(&read(&spec.tokenizer)?, checkpoint.shape().vocabulary())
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
        let layout = printable_layout(cells).map_err(|error| failed(RunStage::Hold)(&error))?;
        let show = hold_page_show(&mut library, held_vocabulary, &layout, DEFAULT_NODE_LIMIT)
            .map_err(|error| failed(RunStage::Hold)(&error))?;
        let policy: ComponentPolicy =
            spec.policy.parse().map_err(|error| failed(RunStage::Run)(&error))?;
        let empty = PageState::empty(&layout);
        let prompt = ShownPrompt {
            bytes: spec.prompt.as_bytes(),
            tokens: PromptTokens::Spaced { begin: BEGINNING },
            empty: &empty,
        };
        let options = WindowOptions {
            count: spec.tokens,
            end: None,
            width: spec.window.width,
            keep: spec.window.keep,
        };
        let drawing = match &table {
            Some(table) => Drawing::Drawn { table, seed },
            None => Drawing::Greatest,
        };
        let run = window::shown::<LlamaGeneration, PageSink>(
            &mut library,
            (&model, &show),
            prompt,
            options,
            drawing,
            policy,
            |_| (),
        )
        .map_err(|error| failed(RunStage::Run)(&error))?;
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
            layout,
            journal,
            intervals,
            pages,
            tokens: run.tokens,
            text,
        })
    }

    /// The constants the journal is rebuilt with.
    fn held(&self) -> HeldTable<'_> {
        let drawing = match &self.table {
            Some(table) => Drawing::Drawn { table, seed: self.seed },
            None => Drawing::Greatest,
        };
        let mut held = window::held_table(&self.model, drawing);
        held.page(&self.show, &self.library, DEFAULT_NODE_LIMIT);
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

    /// Where the cells of the screen of a page lie in its display's
    /// diagram.
    #[must_use]
    pub fn ribbon(&self) -> Ribbon {
        Ribbon { size: self.layout.binary().size(), shape: self.layout.shape() }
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
            return Ok(<Page>::encode(&PageState::empty(&self.layout), store).term());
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
        // The chain binds its roots one after another, and its body is the
        // tuple of the applications, in the order of their intervals.
        let mut body = self.current();
        while let Node::App(function, _) = store.node(body) {
            let Node::Abs(inner) = store.node(function) else { break };
            body = inner;
        }
        let intervals = self.run.intervals();
        if let Some(applications) = record(store, body, 1)
            && applications.len() == intervals.len()
        {
            for (application, interval) in applications.into_iter().zip(intervals) {
                if let Some(region) = component_region(interval.component) {
                    regions.push((region, application));
                }
            }
        }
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
        Page::display(&self.store, page).map_err(|error| failed(RunStage::Page)(&error))
    }
}

/// The screen of one page: its pixels as runs along its rows.
///
/// A page's screen is its display drawn as a diagram, every pixel of the
/// display a square cell holding the diagram of that pixel, lit or not; the
/// cells that show an unlit pixel are left out, so that the text stands
/// on black.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Screen {
    /// Its size.
    pub dimensions: Dimensions,
    /// Every run of lit pixels outside the cells of unlit pixels: its row,
    /// its first column and the column after its last.
    pub runs: Vec<(u32, u32, u32)>,
}

/// The pixels of one cell of a screen, row after row, those past the
/// screen's edge unlit.
type Cell = Vec<bool>;

/// Whether the pixel at a column and a row of a bitmap is lit.
struct Lit<'bitmap> {
    rows: Vec<&'bitmap [u8]>,
    width: u32,
}

impl<'bitmap> Lit<'bitmap> {
    fn new(bitmap: &'bitmap Bitmap) -> Self {
        Self { rows: bitmap.packed_rows().collect(), width: bitmap.dimensions().width.get() }
    }

    fn at(&self, column: u32, row: u32) -> bool {
        let Some(bytes) = self.rows.get(row as usize) else { return false };
        column < self.width && bytes[(column / 8) as usize] & (0x80 >> (column % 8)) != 0
    }

    /// The cell at `(across, down)`, cells of `side` pixels a side.
    fn cell(&self, (across, down): (u32, u32), side: u32) -> Cell {
        let (left, top) = (across * side, down * side);
        (top..top + side)
            .flat_map(|row| (left..left + side).map(move |column| (column, row)))
            .map(|(column, row)| self.at(column, row))
            .collect()
    }

    /// How many cells of `side` there are across and down.
    fn cells(&self, side: u32) -> (u32, u32) {
        let height = u32::try_from(self.rows.len()).expect("a bitmap's height");
        (self.width.div_ceil(side), height.div_ceil(side))
    }
}

/// A digest of every cell of `bitmap`, of `side` pixels a side, row after
/// row of cells: of the empty page, what each cell shows unlit.
fn cell_digests(bitmap: &Bitmap, side: u32) -> Vec<u64> {
    let lit = Lit::new(bitmap);
    let side = side.max(1);
    let (across, down) = lit.cells(side);
    let mut digests = Vec::with_capacity((across * down) as usize);
    for cell_row in 0..down {
        for cell_column in 0..across {
            let mut hasher = DefaultHasher::new();
            lit.cell((cell_column, cell_row), side).hash(&mut hasher);
            digests.push(hasher.finish());
        }
    }
    digests
}

impl Screen {
    /// The screen of `bitmap`, in cells of `side` pixels a side, with the
    /// cells that show what the cell in their place shows unlit, by its
    /// digest in `unlit`, left out.
    fn of(bitmap: &Bitmap, side: u32, unlit: &[u64]) -> Self {
        let dimensions = bitmap.dimensions();
        let width = dimensions.width.get();
        let lit = Lit::new(bitmap);
        let side = side.max(1);
        let (across, _) = lit.cells(side);
        let dark: Vec<bool> = cell_digests(bitmap, side)
            .into_iter()
            .zip(unlit.iter().copied().map(Some).chain(std::iter::repeat(None)))
            .map(|(digest, unlit)| unlit == Some(digest))
            .collect();
        let shown = |column: u32, row: u32| {
            lit.at(column, row) && !dark[((row / side) * across + column / side) as usize]
        };
        let mut runs = Vec::new();
        for row in 0..dimensions.height.get() {
            let mut column = 0;
            while column < width {
                if shown(column, row) {
                    let start = column;
                    while column < width && shown(column, row) {
                        column += 1;
                    }
                    runs.push((row, start, column));
                } else {
                    column += 1;
                }
            }
        }
        Self { dimensions, runs }
    }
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

/// Which pixels of a display are lit, row after row, as its screen shows
/// them in cells of `side` pixels a side.
fn lit_pixels(screen: &Screen, side: u32, shape: Shape) -> Vec<bool> {
    let mut lit = vec![false; usize::try_from(shape.pixels()).unwrap_or(usize::MAX)];
    for &(row, start, end) in &screen.runs {
        let y = row / side;
        if y >= shape.rows || end <= start {
            continue;
        }
        for x in start / side..=((end - 1) / side).min(shape.columns - 1) {
            lit[(y * shape.columns + x) as usize] = true;
        }
    }
    lit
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
/// first, then the result of every append once it is reduced.
pub struct RunPage {
    run: Rc<RecordedRun>,
    unpacker: Unpacker,
    store: TermStore,
    /// The empty page's term and screen, then every page's, once made.
    pages: Vec<Option<(TermId, Screen)>>,
    /// For each page, once known, the page that lit each pixel of its
    /// display, as [`RunPage::writers`] gives them.
    writers: Vec<Option<Vec<PageNumber>>>,
    current: usize,
    /// The side of a pixel's cell on a screen.
    side: u32,
    /// A digest of what the cell in each place shows unlit.
    unlit: Vec<u64>,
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
    /// Fails if the empty page cannot be drawn.
    pub fn new(run: Rc<RecordedRun>) -> Result<Self, SourceError> {
        let mut store = TermStore::new();
        let empty = <Page>::encode(&PageState::empty(&run.layout), &mut store).term();
        let screen = page_screen(&store, empty, &run.layout)
            .map_err(|error| failed(RunStage::Page)(&error))?;
        let side = cell_side(run.layout.binary().size());
        let unlit = cell_digests(&screen, side);
        let mut pages = vec![Some((empty, Screen::of(&screen, side, &unlit)))];
        pages.resize(run.pages.len() + 1, None);
        let writers = vec![None; pages.len()];
        let unpacker = Unpacker::new(MachineOptions::DEFAULT);
        Ok(Self { run, unpacker, store, pages, writers, current: 0, side, unlit })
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
    /// Fails if the page cannot be made from the journal or drawn.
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
        let screen = page_screen(&self.store, term, &run.layout)
            .map_err(|error| failed(RunStage::Page)(&error))?;
        self.pages[page] = Some((term, Screen::of(&screen, self.side, &self.unlit)));
        Ok(())
    }

    /// The page shown after `beta_steps` beta-steps of the run.
    #[must_use]
    pub fn page_at(&self, beta_steps: u64) -> PageNumber {
        let shown = self.run.pages.partition_point(|&(from, _)| from <= beta_steps);
        PageNumber(u32::try_from(shown).expect("a run's pages are counted in 32 bits"))
    }

    /// For each pixel of the display of the page shown last, row after
    /// row, the page whose append lit it: text keeps the page that wrote
    /// it as the display scrolls, and an unlit pixel gives the empty page.
    ///
    /// # Errors
    ///
    /// Fails if a page before it cannot be made from the journal or drawn.
    pub fn writers(&mut self) -> Result<&[PageNumber], SourceError> {
        let layout = Rc::clone(&self.run.layout);
        let shape = layout.shape();
        let pitch = shape.rows / layout.cells().rows.max(1);
        let lit = |pages: &[Option<(TermId, Screen)>], page: usize, side| {
            let (_, screen) = pages[page].as_ref().expect("made");
            lit_pixels(screen, side, shape)
        };
        let known = (0..=self.current).rev().find(|&page| self.writers[page].is_some());
        let first = match known {
            Some(page) => page + 1,
            None => {
                // The empty page lights nothing a page writes.
                self.make(0)?;
                let empty = lit(&self.pages, 0, self.side);
                self.writers[0] = Some(vec![PageNumber::default(); empty.len()]);
                1
            }
        };
        for page in first..=self.current {
            self.make(page - 1)?;
            self.make(page)?;
            let before = lit(&self.pages, page - 1, self.side);
            let now = lit(&self.pages, page, self.side);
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

    /// The page shown last, its term and its screen.
    #[must_use]
    pub fn current(&self) -> (TermId, &Screen) {
        let (term, screen) = self.pages[self.current].as_ref().expect("made when reached");
        (*term, screen)
    }

    /// The display of the page shown last, whose diagram its screen is cut
    /// from.
    #[must_use]
    pub fn display(&self) -> TermId {
        let (page, _) = self.current();
        Page::display(&self.store, page).expect("a page made by the run")
    }

    /// The beta-steps of the run.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.run.total()
    }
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
    use lambda_diagram::{Column, Height, Pixel, PixelLimit, Row, Width};

    use super::*;

    /// A bitmap of cells of side two, `cells` across, each lit where its
    /// pattern says, row after row.
    fn bitmap(cells: &[[bool; 4]]) -> Bitmap {
        let width = Width::new(2 * u32::try_from(cells.len()).unwrap());
        let mut bitmap = Bitmap::new(Dimensions::new(width, Height::new(2)), PixelLimit::DEFAULT)
            .expect("small");
        for (index, cell) in (0u32..).zip(cells) {
            for (place, &lit) in (0u32..).zip(cell) {
                if lit {
                    bitmap.set(Column::new(2 * index + place % 2), Row::new(place / 2), Pixel::Lit);
                }
            }
        }
        bitmap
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
    fn a_display_pixel_is_lit_where_its_cell_on_the_screen_has_a_run() {
        let screen = Screen {
            dimensions: Dimensions::new(Width::new(6), Height::new(4)),
            runs: vec![(0, 1, 2), (3, 2, 6)],
        };
        let shape = Shape { columns: 3, rows: 2 };
        assert_eq!(lit_pixels(&screen, 2, shape), [true, false, false, false, true, true]);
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

    #[test]
    fn the_cells_that_show_their_place_unlit_are_left_out_of_a_screen() {
        // Unlit cells differ by place: the third shows another pattern.
        let dark = [true, false, false, false];
        let other = [false, false, false, true];
        let lit = [true, true, true, false];
        let unlit = cell_digests(&bitmap(&[dark, dark, other]), 2);
        let page = bitmap(&[lit, dark, other]);
        let screen = Screen::of(&page, 2, &unlit);
        assert_eq!(screen.runs, vec![(0, 0, 2), (1, 0, 1)]);
        // A cell that shows another place's unlit pattern is not unlit.
        let moved = Screen::of(&bitmap(&[dark, other, lit]), 2, &unlit);
        assert_eq!(moved.runs, vec![(0, 4, 6), (1, 3, 5)]);
        // Nothing is left out where nothing is known unlit.
        let all = Screen::of(&page, 2, &[]);
        assert_eq!(all.runs, vec![(0, 0, 3), (1, 0, 1), (1, 5, 6)]);
    }
}
