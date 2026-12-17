//! What can go wrong making a film.

use std::fmt;

use crate::schedule::ScheduleError;
use crate::source::SourceError;

/// Why a frame could not be made.
#[derive(Debug)]
pub enum FilmError {
    /// A layer's reduction could not go on.
    Source {
        /// The layer.
        layer: String,
        /// Why.
        error: SourceError,
    },
    /// A layer's schedule could not be made.
    Schedule {
        /// The layer.
        layer: String,
        /// Why.
        error: ScheduleError,
    },
    /// A layer's picture could not be drawn through a frame.
    Frame {
        /// The layer.
        layer: String,
        /// Why.
        error: Box<lambda_diagram::Error>,
    },
    /// A layer's step could not be shown in motion.
    Motion {
        /// The layer.
        layer: String,
        /// Why.
        error: String,
    },
}

impl fmt::Display for FilmError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Source { layer, error } => write!(formatter, "layer {layer}: {error}"),
            Self::Schedule { layer, error } => write!(formatter, "layer {layer}: {error}"),
            Self::Frame { layer, error } => write!(formatter, "layer {layer}: {error}"),
            Self::Motion { layer, error } => write!(formatter, "layer {layer}: {error}"),
        }
    }
}

impl std::error::Error for FilmError {}
