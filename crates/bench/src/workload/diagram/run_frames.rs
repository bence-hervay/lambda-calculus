//! The frames of a model's run that a film draws, one after another.
//!
//! A llama of the shape of stories260K, its weights drawn from a seeded
//! generator, writes after a prompt in a window, as one staged run of the
//! library's loop that reduces every application and journals it. The
//! frames are those of the term of the whole run, the chain of every
//! application bound one after another, as a film shows its first forward
//! pass: each reached from the one before by the machine, read back as
//! its shared form, measured, its regions found, and its coverage worked
//! out at 1920 × 1080 with the values the application under way takes
//! marked, those large enough not to be shared with every equal term of
//! the run. That is the call path of a film's run layer, from
//! [`Unpacker::run_term_at`] to [`Layouter::frame_coverage_marked`], with
//! one machine, one store and one layouter kept from frame to frame.
//!
//! The first frame is drawn before the clock starts: it builds the run's
//! term and reduces it up to there, which a film does once. A frame's
//! output is its coverages, and a pass sums them into a [`FramesDigest`]:
//! two passes, and two versions of the engines, draw the same frames if
//! their digests are the same.

use std::cell::Cell;
use std::collections::HashSet;
use std::fmt;
use std::rc::Rc;
use std::time::{Duration, Instant};

use lambda_diagram::{
    Bands, Column, Coverages, Dimensions, Frame, Height, Layouter, Lead, LocateOptions, PixelLimit,
    Position, Row, ScaleRatio, Skip, Style, Width,
};
use lambda_emulate::integer::{IntegerModel, QuantiseOptions};
use lambda_emulate::run::ComponentPolicy;
use lambda_emulate::run::journal::{Journal, Role, Sources, Unpacker};
use lambda_emulate::run::window::{self, Drawing, WindowOptions};
use lambda_emulate::{
    Classifier, Constants, FloatMatrix, FloatModel, FloatWeights, LayerWeights, Shape, Sizes,
    TokenId,
};
use lambda_library::components::model::llama::{HeldModel, LlamaGeneration};
use lambda_library::{Library, StandardLibrary};
use lambda_reduce::MachineOptions;
use lambda_term::random::SplitMix64;
use lambda_term::{Node, NodeLimit, TermId, TermStore};

use crate::measure::{Counter, Counts};
use crate::workload::{Engine, Family, Problem, Size, Workload, WorkloadError};

/// The sizes of stories260K.
const SIZES: Sizes = Sizes {
    width: 64,
    hidden: 172,
    layers: 5,
    heads: 8,
    key_value_heads: 4,
    vocabulary: 512,
    context: 512,
};

/// The prompt: the beginning of a text and five tokens.
const PROMPT: [u32; 6] = [1, 403, 407, 261, 378, 30];

/// The width of a frame in pixels.
pub const FRAME_WIDTH: u32 = 1920;

/// The height of a frame in pixels.
pub const FRAME_HEIGHT: u32 = 1080;

/// The frames a film spends on the first forward pass, which set how far
/// apart in beta-steps two frames are.
const FRAMES_OF_THE_PASS: u64 = 480;

/// The frame of the pass the first frame drawn is: a quarter of the way
/// in, where a film's run starts to fill the screen.
const FIRST_FRAME: u64 = 120;

/// The nodes a frame's shared form may take, as a film allows.
const FORM_NODES: NodeLimit = NodeLimit::nodes(50_000_000);

/// The occurrences of each region a frame finds, as a film finds them.
const REGION_OCCURRENCES: u32 = 4;

/// The fewest distinct nodes a value has that a frame marks, as a film
/// marks them: a smaller one, a number or a boolean, the store shares
/// with every equal term of the run, and marking it would mark them all.
const MARKED_NODES: usize = 64;

/// The most values a frame marks.
const MOST_MARKS: usize = 8;

/// The most frames a pass draws: those left of the first forward pass.
pub const MAXIMUM_FRAMES: Size = Size::new(FRAMES_OF_THE_PASS - FIRST_FRAME);

/// The staged run whose frames are drawn, and where they are.
pub struct RunFrames {
    library: Library,
    model: HeldModel,
    journal: Journal,
    /// The beta-steps of the run the frames show, the first drawn before
    /// the clock starts.
    steps: Vec<u64>,
    /// The digest of the frames, once a pass has drawn them.
    digest: Cell<Option<FramesDigest>>,
}

impl fmt::Debug for RunFrames {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RunFrames")
            .field("applications", &self.journal.len())
            .field("steps", &self.steps)
            .finish_non_exhaustive()
    }
}

/// What the frames of one pass came to: a digest of their coverages, the
/// same for the same frames.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FramesDigest(pub u64);

/// What a pass over the frames took and drew.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FramesDrawn {
    /// The time the frames after the first took.
    pub time: Duration,
    /// What they counted.
    pub counts: Counts,
    /// What they came to.
    pub digest: FramesDigest,
}

/// Why a pass could not draw its frames.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FramesFailed(pub String);

impl fmt::Display for FramesFailed {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl RunFrames {
    /// Stages the run and places `frames` frames, and one before them, a
    /// film's frame apart from a quarter of the way into its first forward
    /// pass on.
    ///
    /// # Errors
    ///
    /// Fails if the model cannot be held or the run stops.
    pub fn new(frames: Size) -> Result<Self, FramesFailed> {
        Self::of_model(SIZES, frames)
    }

    /// [`new`](Self::new), with a model of other sizes.
    fn of_model(sizes: Sizes, frames: Size) -> Result<Self, FramesFailed> {
        let float = model(sizes);
        let integer = IntegerModel::quantise(&float, QuantiseOptions::STORIES_260K)
            .map_err(|error| failed("quantising", &error))?;
        let weights = integer.model_weights().map_err(|error| failed("weights", &error))?;
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let model = window::hold_model(&mut library, Rc::new(weights));
        let policy: ComponentPolicy = "reduce,model_llama_window=descend"
            .parse()
            .map_err(|error| failed("the policy", &error))?;
        let prompt: Vec<TokenId> = PROMPT.iter().map(|&token| TokenId::new(token)).collect();
        let options = WindowOptions { count: 1, end: None, width: 64, keep: 8 };
        let run = window::staged::<LlamaGeneration>(
            &mut library,
            &model,
            &prompt,
            options,
            Drawing::Greatest,
            policy,
            |_| (),
        )
        .map_err(|error| failed("the run", &error))?;
        let journal = run.journal;
        let pass = journal
            .intervals()
            .into_iter()
            .find(|interval| interval.component == "model_llama_step")
            .ok_or_else(|| FramesFailed("the run made no step of the model".to_owned()))?;
        let apart = ((pass.end - pass.start) / FRAMES_OF_THE_PASS).max(1);
        let steps =
            (0..=frames.get()).map(|frame| pass.start + (FIRST_FRAME + frame) * apart).collect();
        Ok(Self { library, model, journal, steps, digest: Cell::new(None) })
    }

    /// Draws the frames, the first before the clock starts, each in turn
    /// on one machine, store and layouter, and checks that they come to
    /// what the first pass drew.
    ///
    /// # Errors
    ///
    /// Fails if a frame cannot be made or drawn, or if the frames differ
    /// from those of the first pass.
    pub fn draw(&self) -> Result<FramesDrawn, FramesFailed> {
        let held = window::held_table(&self.model, Drawing::Greatest);
        let sources = Sources { journal: &self.journal, library: &self.library, held: &held };
        let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
        let mut store = TermStore::new();
        let mut layouter = Layouter::new(Style::Standard);
        let mut digest = Fnv::new();
        let (mut time, mut segments, mut nodes) = (Duration::ZERO, 0_u64, 0_u64);
        let mut regions: Option<Vec<TermId>> = None;
        for (index, &step) in self.steps.iter().enumerate() {
            let started = Instant::now();
            let reached = unpacker
                .run_term_at(sources, step, &mut store, FORM_NODES)
                .map_err(|error| FramesFailed(format!("reaching step {step}: {error}")))?;
            let tracked = unpacker
                .tracked_at(sources, step, &mut store)
                .map_err(|error| FramesFailed(format!("tracking step {step}: {error}")))?;
            let mut marks: Vec<TermId> = Vec::new();
            for part in tracked.arguments {
                let value = matches!(part.role, Role::Value | Role::Prepared(_));
                if value && !marks.contains(&part.term) && is_marked(&store, part.term) {
                    marks.push(part.term);
                }
            }
            marks.truncate(MOST_MARKS);
            let parts = match &regions {
                Some(parts) => parts.clone(),
                None => {
                    let constants = unpacker
                        .constants(sources, &mut store)
                        .map_err(|error| FramesFailed(format!("the constants: {error}")))?;
                    let parts: Vec<TermId> = constants.iter().map(|part| part.term).collect();
                    regions = Some(parts.clone());
                    parts
                }
            };
            let extent = layouter.extent(&store, reached.term);
            let options = LocateOptions { occurrences: REGION_OCCURRENCES };
            let placements = layouter.locate_with(&store, reached.term, &parts, options);
            let frame = frame(extent.width, extent.height);
            let marked = layouter
                .frame_coverage_marked(&store, reached.term, frame, &marks, PixelLimit::DEFAULT)
                .map_err(|error| FramesFailed(format!("drawing step {step}: {error}")))?;
            if index == 0 {
                continue;
            }
            time += started.elapsed();
            segments = segments.saturating_add(extent.segments);
            nodes = nodes.saturating_add(reached.nodes);
            digest.add(step);
            digest.add(extent.width);
            digest.add(extent.height);
            for placed in placements.iter().flatten() {
                digest.add(placed.left);
                digest.add(placed.top);
            }
            digest.coverages(&marked.rest);
            for coverages in &marked.marks {
                digest.coverages(coverages);
            }
        }
        let frames = self.steps.len().saturating_sub(1) as u64;
        let pixels = frames * u64::from(FRAME_WIDTH) * u64::from(FRAME_HEIGHT);
        let beta_steps = match (self.steps.first(), self.steps.last()) {
            (Some(first), Some(last)) => last - first,
            _ => 0,
        };
        let counts = Counts::default()
            .with(Counter::Frames, frames)
            .with(Counter::Pixels, pixels)
            .with(Counter::Segments, segments)
            .with(Counter::FormNodes, nodes)
            .with(Counter::BetaSteps, beta_steps);
        let digest = FramesDigest(digest.0);
        match self.digest.get() {
            None => self.digest.set(Some(digest)),
            Some(first) if first == digest => {}
            Some(first) => {
                return Err(FramesFailed(format!(
                    "the frames came to {:#x}, those of the first pass to {:#x}",
                    digest.0, first.0
                )));
            }
        }
        Ok(FramesDrawn { time, counts, digest })
    }
}

/// Whether a frame marks the value `term`: whether it has at least
/// [`MARKED_NODES`] distinct nodes, counted until there are as many.
fn is_marked(store: &TermStore, term: TermId) -> bool {
    let mut seen = HashSet::new();
    let mut stack = vec![term];
    while let Some(term) = stack.pop() {
        if !seen.insert(term) {
            continue;
        }
        if seen.len() >= MARKED_NODES {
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

/// Why making the run failed: what was being done, and the error.
fn failed(what: &str, error: &dyn fmt::Display) -> FramesFailed {
    FramesFailed(format!("{what}: {error}"))
}

/// The frame a picture of `width` × `height` pixels fills, squeezed on
/// each axis on its own as a film's camera fitting the whole run does.
fn frame(width: u64, height: u64) -> Frame {
    let ratio = |pixels: u32, picture: u64| {
        ScaleRatio::new(u64::from(pixels), picture.max(1)).expect("neither is zero")
    };
    Frame {
        dimensions: Dimensions::new(Width::new(FRAME_WIDTH), Height::new(FRAME_HEIGHT)),
        horizontal: ratio(FRAME_WIDTH, width),
        vertical: ratio(FRAME_HEIGHT, height),
        origin: Position { column: Column::new(0), row: Row::new(0) },
        bands: Bands::ONE,
        lead: Lead::NONE,
        skip: Skip::NONE,
    }
}

/// A model of `sizes` whose weights a generator seeded with one draws.
fn model(sizes: Sizes) -> FloatModel {
    let shape = Shape::new(sizes).expect("the sizes fit");
    let mut generator = SplitMix64::new(1);
    let mut matrix = |rows: usize, columns: usize, spread: f64| {
        let entries =
            (0..rows * columns).map(|_| ((generator.next_unit() - 0.5) * spread) as f32).collect();
        FloatMatrix::new(rows, columns, entries).expect("rows × columns entries")
    };
    let (width, hidden, key_value) = (shape.width(), shape.hidden(), shape.key_value_width());
    let gains = |count: usize| vec![1.0_f32; count];
    let layers = (0..shape.layers())
        .map(|_| LayerWeights {
            attention_norm: gains(width),
            query: matrix(width, width, 0.5),
            key: matrix(key_value, width, 0.5),
            value: matrix(key_value, width, 0.5),
            output: matrix(width, width, 0.5),
            feed_forward_norm: gains(width),
            gate: matrix(hidden, width, 0.5),
            up: matrix(hidden, width, 0.5),
            down: matrix(width, hidden, 0.5),
        })
        .collect();
    let weights = FloatWeights {
        embedding: matrix(shape.vocabulary(), width, 2.0),
        layers,
        final_norm: gains(width),
        classifier: Classifier::Tied,
    };
    FloatModel::new(shape, Constants::LLAMA, weights).expect("weights of the shape's sizes")
}

/// A digest of 64 bits, Fowler, Noll and Vo's, of a sequence of numbers.
struct Fnv(u64);

impl Fnv {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn add(&mut self, value: u64) {
        for byte in value.to_le_bytes() {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    /// Adds every pixel's coverage, row by row.
    fn coverages(&mut self, coverages: &Coverages) {
        for row in 0..FRAME_HEIGHT {
            for column in 0..FRAME_WIDTH {
                match coverages.get(Column::new(column), Row::new(row)) {
                    Some(coverage) if coverage.lit() > 0 => {
                        self.add(u64::from(column) | u64::from(row) << 32);
                        self.add(coverage.lit() as u64);
                        self.add((coverage.lit() >> 64) as u64);
                        self.add(coverage.area() as u64);
                        self.add((coverage.area() >> 64) as u64);
                    }
                    _ => {}
                }
            }
        }
    }
}

/// The problems of `size` frames: one, the run.
///
/// # Errors
///
/// Fails if `size` is past [`MAXIMUM_FRAMES`] or the run cannot be made.
pub fn problems(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    if size > MAXIMUM_FRAMES {
        return Err(WorkloadError::SizeTooLarge { size, maximum: MAXIMUM_FRAMES });
    }
    let frames = RunFrames::new(size).map_err(|failed| WorkloadError::Run(failed.0))?;
    Ok(vec![Problem::frames(format!("{size} frames of a stories260K-shaped run"), frames)])
}

/// The frames of the run, drawn as a film draws them.
#[must_use]
pub fn workload() -> Workload {
    Workload {
        name: "diagram/run-frames".to_owned(),
        family: Family::Diagram,
        engine: Engine::Frames,
        summary: "frames of a stories260K-shaped run's term, reached, read back and covered at \
                  1920x1080"
            .to_owned(),
        size_unit: "frames",
        size: Size::new(4),
        quick_size: Size::new(1),
        build: Box::new(problems),
    }
}

#[cfg(test)]
mod tests;
