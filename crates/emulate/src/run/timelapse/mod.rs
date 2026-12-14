//! A timelapse of a staged run: its term, rebuilt from the journal, at
//! evenly spaced beta-steps of the run, each drawn into a frame of one size
//! at one scale as the run reaches it.
//!
//! The run's term is the chain of its bindings
//! ([`Unpacker::run_term_at`]): the machine reduces it once, from the
//! first frame to the last, and at each frame its state is read off as its
//! shared form, drawn and let go. Every frame is drawn at the scale of the
//! largest, so a first pass measures the picture of each frame on the
//! graph, without drawing it, and a second draws them; the pictures are
//! cut into bands stacked like lines of text, as a run's term is far wider
//! than high. Nothing of a frame is kept but what the store holds of its
//! shared form, which the next frame mostly shares.

use std::fmt;
use std::time::{Duration, Instant};

use lambda_diagram::{
    Anchor, Aspect, Dimensions, Framing, Greymap, Height, Layouter, PictureSize, PixelLimit,
    Rounding, Style,
};
use lambda_term::{NodeLimit, TermStore};

use super::journal::{Sources, UnpackError, Unpacker};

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
    /// The nodes building its shared form took.
    pub nodes: u64,
    /// The nodes of the store after it.
    pub store_nodes: usize,
    /// The time from the frame before, reducing and drawing.
    pub time: Duration,
}

/// Why a timelapse stopped.
#[derive(Debug)]
pub enum TimelapseError {
    /// The run's term could not be built or reduced.
    Unpack(UnpackError),
    /// A frame could not be drawn.
    Diagram(lambda_diagram::Error),
}

impl fmt::Display for TimelapseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unpack(error) => write!(formatter, "the run's term: {error}"),
            Self::Diagram(error) => write!(formatter, "a frame: {error}"),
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
    // The size that encloses every picture, measured on the graph.
    let mut layouter = Layouter::new(Style::Standard);
    let mut largest = PictureSize { width: 0, height: 0 };
    {
        let mut store = TermStore::new();
        for &beta_steps in &steps {
            let reached = unpacker.run_term_at(sources, beta_steps, &mut store, options.limit)?;
            largest = largest.enclosing(layouter.picture_size(&store, reached.term));
        }
    }
    layouter.clear();
    let framing = Framing::Bands {
        frame: options.frame,
        count: None,
        gap: Height::new(0),
        anchor: Anchor::BottomLeft,
        aspect: Aspect::SQUARE,
    };
    let fixed = framing.frame(largest).map_err(lambda_diagram::Error::from)?;
    let mut store = TermStore::new();
    let mut costs = Vec::with_capacity(steps.len());
    for (index, &beta_steps) in steps.iter().enumerate() {
        let started = Instant::now();
        let reached = unpacker.run_term_at(sources, beta_steps, &mut store, options.limit)?;
        let greymap = layouter.draw_frame(
            &store,
            reached.term,
            fixed,
            Rounding::Visible,
            PixelLimit::DEFAULT,
        )?;
        let cost = FrameCost {
            beta_steps,
            nodes: reached.nodes,
            store_nodes: store.len(),
            time: started.elapsed(),
        };
        frame(index, &greymap, cost);
        costs.push(cost);
    }
    Ok(costs)
}
