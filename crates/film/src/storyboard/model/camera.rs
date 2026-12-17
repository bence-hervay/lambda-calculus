//! A layer's camera: when it moves, what it frames, and how it fits.

use super::run::RunRegion;
use crate::picture::PictureBox;
use crate::time::{Easing, Seconds};

/// From a moment of the shot on, what the camera looks at.
#[derive(Clone, PartialEq, Debug)]
pub struct CameraKey {
    /// When the camera starts to turn to it, from the start of the shot.
    pub at: Seconds,
    /// What it looks at.
    pub target: CameraTarget,
    /// Of the target, only this box, in pixels of the picture from the
    /// target's top left; it may reach past the target.
    pub area: Option<PictureBox>,
    /// How the target fills the layer.
    pub fit: Fit,
    /// The part of the layer left empty around the target on each side,
    /// from 0 to below a half.
    pub margin: f64,
    /// How the camera moves to it.
    pub easing: Easing,
    /// How long it takes.
    pub over: Seconds,
}

/// What a camera looks at.
#[derive(Clone, PartialEq, Debug)]
pub enum CameraTarget {
    /// The whole picture.
    Whole,
    /// The first occurrence of a mark.
    Mark(String),
    /// The regions of a run's term that the layer colours: those named,
    /// or all of them if none is.
    Regions(Vec<RunRegion>),
    /// In a run's term, the grid of the display of the page the run shows
    /// then, where the term holds it whole, so that a page layer that
    /// shows the same grid, fitted the same, lies on it pixel for pixel.
    Display,
}

/// How a target fills a layer.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Fit {
    /// At its actual size, a pixel of the picture a pixel of the layer:
    /// along each axis, its middle on the layer's where it fits within the
    /// margin, and otherwise its start the margin in, however much of it
    /// that leaves out.
    Actual,
    /// With its proportions kept.
    Keep,
    /// Squeezed along one axis, so as to fill more of the layer, by at
    /// most this factor; a picture far wider than high fills the layer.
    Squeeze(f64),
    /// This part of its height, from its top, filling the layer's height
    /// within the margin, its proportions kept, and its left the margin in
    /// from the layer's, however much of it that leaves out: a close view
    /// of the first line of a display from its start.
    Top(f64),
}
