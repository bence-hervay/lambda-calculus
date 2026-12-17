//! When, within a beta-step, its morph goes and its parts are lit.

use crate::storyboard::Motion;
use crate::time::Easing;

/// When a step's parts light up, move and go back to rest within the
/// step, and how: lit from its start to `start`, moved from `start` to
/// `end`, eased, and back at rest from `end` to its end. Every line is at
/// rest as the step starts and as it ends, so a step's order of lines,
/// which differs from the next step's, changes only while nothing is lit.
/// These are parts of the step, the same however long it lasts: where a
/// reduction is, in steps and a part of the next, is all a frame needs.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Timing {
    /// The part of the step gone when the morph starts.
    pub start: f64,
    /// The part of the step gone when the morph ends.
    pub end: f64,
    /// How the morph goes, and the lighting up and going back.
    pub easing: Easing,
}

impl Timing {
    /// The timing of `motion`: half its hold to light up and half to go
    /// back to rest, around the morph; with no hold, the morph is the
    /// whole step and nothing lights up.
    #[must_use]
    pub fn new(motion: Motion) -> Self {
        let held = motion.hold.clamp(0.0, 1.0);
        Self { start: held / 2.0, end: 1.0 - held / 2.0, easing: motion.easing }
    }

    /// How far the morph has gone `within` the step, from 0 to 1, eased.
    #[must_use]
    pub fn progress(&self, within: f64) -> f64 {
        if within <= self.start {
            0.0
        } else if within >= self.end {
            1.0
        } else {
            self.easing.apply((within - self.start) / (self.end - self.start))
        }
    }

    /// When the step counts: as its morph ends and the new diagram settles.
    #[must_use]
    pub fn landing(&self) -> f64 {
        self.end
    }

    /// How far the step's parts are lit `within` it, from 0 to 1:
    /// lighting up before the morph, lit through it, and going back to
    /// rest after it; never, with no hold.
    #[must_use]
    pub fn lit(&self, within: f64) -> f32 {
        let envelope = if within <= 0.0 || within >= 1.0 || self.start <= 0.0 {
            0.0
        } else if within < self.start {
            self.easing.apply(within / self.start)
        } else if within > self.end {
            self.easing.apply((1.0 - within) / (1.0 - self.end))
        } else {
            1.0
        };
        envelope as f32
    }
}
