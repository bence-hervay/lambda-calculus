//! A storyboard as the film reads it: typed, checked, with every name
//! resolved.

mod camera;
mod card;
mod display;
mod film;
mod layer;
mod run;
mod steps;

use crate::time::Seconds;

pub use self::camera::{CameraKey, CameraTarget, Fit};
pub use self::card::{Beats, Card, Outcome, Replay, Said, StandsFor};
pub use self::display::{Average, Contrast, Newest, Stretch, Tone, Turn};
pub use self::film::{
    Corner, Counter, FadeOut, Film, FrameSize, Palette, Shot, ShotCounter, ShotIndex, Tempo,
};
pub use self::layer::{
    Appearance, Caption, CaptionPosition, Engine, Fade, Flight, Ground, Layer, LayerIndex, Move,
    Place, SourceSpec,
};
pub use self::run::{PageCells, RunDrawing, RunIndex, RunRegion, RunSpec, RunView, RunWindow};
pub use self::steps::{
    Beat, BeatPosition, CopyTint, MarkRule, MarkSpec, Motion, Pace, StepStyle, StepsSpec,
};

/// A whole storyboard.
#[derive(Clone, PartialEq, Debug)]
pub struct Storyboard {
    /// The film as a whole.
    pub film: Film,
    /// The hues the marks may name.
    pub palette: Palette,
    /// The shots, in order: each starts where the one before ends.
    pub shots: Vec<Shot>,
    /// The layers of every shot, in the order they are drawn.
    pub layers: Vec<Layer>,
    /// The runs of models the layers show.
    pub runs: Vec<RunSpec>,
}

impl Storyboard {
    /// The length of the film.
    #[must_use]
    pub fn length(&self) -> Seconds {
        self.shots.last().map_or(Seconds::ZERO, |shot| shot.start.plus(shot.length))
    }

    /// The film's counter as shot `shot` shows it: in the film's corner or
    /// the shot's own, or none if the film has none or the shot hides it.
    #[must_use]
    pub fn counter_in(&self, shot: ShotIndex) -> Option<Counter> {
        let counter = self.film.counter?;
        match self.shots[shot.0].counter {
            ShotCounter::Film => Some(counter),
            ShotCounter::At(corner) => Some(Counter { corner, ..counter }),
            ShotCounter::Off => None,
        }
    }
}
