//! A timelapse of a staged run: its term, rebuilt from the journal, at
//! evenly spaced beta-steps of the run, each drawn into a frame of one size
//! at one scale as the run reaches it.
//!
//! The run's term is the chain of its bindings
//! ([`Unpacker::run_term_at`]): the machine reduces it once, from the
//! first frame to the last, and at each frame its state is read off as its
//! shared form into one store. Every frame is drawn at the scale of the
//! largest, so this first pass measures the picture of each frame on the
//! graph, without drawing it, and a second draws the frames from the
//! store; the pictures are cut into bands stacked like lines of text, as
//! a run's term is far wider than high. Nothing of a frame is kept but
//! what the store holds of its shared form, which the next frame mostly
//! shares, and its handle.
//!
//! One layouter serves both passes and keeps what it measured, so every
//! subterm is measured once in the whole timelapse: the subterms a frame
//! shares with the frames before it cost it nothing, and a model's
//! weights, constants the shared form writes as themselves, are measured
//! with the first frame and never again.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use lambda_diagram::export::{ExportError, GreymapEncoding};
use lambda_diagram::{
    Anchor, Aspect, Dimensions, Framing, Greymap, Height, Layouter, PictureFormat, PictureSize,
    PixelLimit, Rounding, Style,
};
use lambda_term::{NodeLimit, TermStore};

use super::journal::{EntryIndex, Journal, Sources, UnpackError, Unpacker};

#[cfg(test)]
mod tests;

/// The frames of a timelapse.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TimelapseOptions {
    /// How many frames, the run's start and its end among them: two or
    /// more.
    pub frames: u64,
    /// The size of every frame.
    pub frame: Dimensions,
    /// The most nodes the shared form of one frame may take to build.
    pub limit: NodeLimit,
}

/// What one frame of a timelapse took.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FrameCost {
    /// The beta-steps of the run it shows the term after.
    pub beta_steps: u64,
    /// The nodes building its shared form took: none once the run is
    /// finished, as the machine has read its normal form back already.
    pub nodes: u64,
    /// The nodes of the store after it.
    pub store_nodes: usize,
    /// The subterms of its term the layouter measured: those no frame
    /// before it had.
    pub measured: u64,
    /// The time it took, reducing to it, reading its term off, measuring
    /// and drawing it.
    pub time: Duration,
}

/// Why a timelapse stopped.
#[derive(Debug)]
pub enum TimelapseError {
    /// The run's term could not be built or reduced.
    Unpack(UnpackError),
    /// A frame could not be drawn.
    Diagram(lambda_diagram::Error),
    /// A frame could not be written.
    Write {
        /// The file.
        path: PathBuf,
        /// What went wrong.
        error: ExportError,
    },
    /// The directory could not be made.
    Directory {
        /// The directory.
        path: PathBuf,
        /// What went wrong.
        error: io::Error,
    },
}

impl fmt::Display for TimelapseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unpack(error) => write!(formatter, "the run's term: {error}"),
            Self::Diagram(error) => write!(formatter, "a frame: {error}"),
            Self::Write { path, error } => write!(formatter, "{}: {error}", path.display()),
            Self::Directory { path, error } => write!(formatter, "{}: {error}", path.display()),
        }
    }
}

impl std::error::Error for TimelapseError {}

impl From<UnpackError> for TimelapseError {
    fn from(error: UnpackError) -> Self {
        Self::Unpack(error)
    }
}

impl From<lambda_diagram::Error> for TimelapseError {
    fn from(error: lambda_diagram::Error) -> Self {
        Self::Diagram(error)
    }
}

/// The beta-steps the run of `journal` took in its reductions: the length
/// of its timelapse.
#[must_use]
pub fn run_beta_steps(journal: &Journal) -> u64 {
    (0..journal.len())
        .filter_map(|index| journal.entry(EntryIndex::new(index)).cost_in_run)
        .map(|cost| cost.beta_steps)
        .fold(0, u64::saturating_add)
}

/// The beta-steps of the run `options.frames` frames are drawn after, of
/// a run of `total` beta-steps: evenly spaced, the first at none and the
/// last at `total`.
///
/// # Panics
///
/// Panics if `options.frames` is fewer than two.
#[must_use]
pub fn frame_steps(total: u64, options: TimelapseOptions) -> Vec<u64> {
    assert!(options.frames >= 2, "a timelapse has a first frame and a last");
    let last = u128::from(options.frames - 1);
    (0..options.frames)
        .map(|frame| {
            let step = u128::from(total) * u128::from(frame) / last;
            u64::try_from(step).expect("within the run's beta-steps")
        })
        .collect()
}

/// Draws the timelapse of a run of `total` beta-steps whose journal and
/// library are `sources`, and hands every frame to `frame` as it is drawn,
/// with what it took: what every frame took.
///
/// # Errors
///
/// Fails if the run's term cannot be built or reduced as far as a frame
/// asks, or a frame cannot be drawn.
///
/// # Panics
///
/// Panics if `options.frames` is fewer than two.
pub fn timelapse(
    unpacker: &mut Unpacker,
    sources: Sources<'_, '_>,
    total: u64,
    options: TimelapseOptions,
    mut frame: impl FnMut(usize, &Greymap, FrameCost),
) -> Result<Vec<FrameCost>, TimelapseError> {
    let steps = frame_steps(total, options);
    // The term of every frame, and the size that encloses every picture,
    // measured on the graph.
    let mut layouter = Layouter::new(Style::Standard);
    let mut largest = PictureSize { width: 0, height: 0 };
    let mut store = TermStore::new();
    let mut reached = Vec::with_capacity(steps.len());
    for &beta_steps in &steps {
        let started = Instant::now();
        let before = layouter.metrics().subterms_measured;
        let frame = unpacker.run_term_at(sources, beta_steps, &mut store, options.limit)?;
        largest = largest.enclosing(layouter.picture_size(&store, frame.term));
        let cost = FrameCost {
            beta_steps,
            nodes: frame.nodes,
            store_nodes: store.len(),
            measured: layouter.metrics().subterms_measured - before,
            time: started.elapsed(),
        };
        reached.push((frame.term, cost));
    }
    let framing = Framing::Bands {
        frame: options.frame,
        count: None,
        gap: Height::new(0),
        anchor: Anchor::BottomLeft,
        aspect: Aspect::SQUARE,
    };
    let fixed = framing.frame(largest).map_err(lambda_diagram::Error::from)?;
    let mut costs = Vec::with_capacity(steps.len());
    for (index, (term, mut cost)) in reached.into_iter().enumerate() {
        let started = Instant::now();
        let before = layouter.metrics().subterms_measured;
        let greymap =
            layouter.draw_frame(&store, term, fixed, Rounding::Visible, PixelLimit::DEFAULT)?;
        cost.measured += layouter.metrics().subterms_measured - before;
        cost.time += started.elapsed();
        frame(index, &greymap, cost);
        costs.push(cost);
    }
    Ok(costs)
}

/// Draws the timelapse of the run of `sources` into `directory`, made if it
/// is not there, as PNG files `frame-000000.png` on, each written as it is
/// drawn, and hands what each took to `report`: what every frame took.
///
/// # Errors
///
/// Fails as [`timelapse`] does, or if the directory or a file cannot be
/// written; the frames before stay written.
///
/// # Panics
///
/// Panics if `options.frames` is fewer than two.
pub fn write_frames(
    unpacker: &mut Unpacker,
    sources: Sources<'_, '_>,
    options: TimelapseOptions,
    directory: &Path,
    mut report: impl FnMut(usize, FrameCost),
) -> Result<Vec<FrameCost>, TimelapseError> {
    std::fs::create_dir_all(directory)
        .map_err(|error| TimelapseError::Directory { path: directory.to_path_buf(), error })?;
    let encoding = GreymapEncoding::of(PictureFormat::Png).expect("PNG holds greys");
    let total = run_beta_steps(sources.journal);
    let mut failure = None;
    let costs = timelapse(unpacker, sources, total, options, |index, greymap, cost| {
        if failure.is_some() {
            return;
        }
        let path = directory.join(format!("frame-{index:06}.png"));
        let written = std::fs::File::create(&path)
            .map_err(ExportError::from)
            .and_then(|file| encoding.write(greymap, io::BufWriter::new(file)));
        match written {
            Ok(()) => report(index, cost),
            Err(error) => failure = Some(TimelapseError::Write { path, error }),
        }
    })?;
    failure.map_or(Ok(costs), Err)
}
