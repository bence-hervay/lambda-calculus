//! Time in a film: seconds, frames and how a motion is eased.

mod easing;

use std::fmt;
use std::num::NonZeroU32;

pub use self::easing::Easing;

/// A length or a moment of time, in seconds, finite and not negative.
#[derive(Clone, Copy, PartialEq, PartialOrd, Debug, Default)]
pub struct Seconds(f64);

impl Seconds {
    /// No time at all.
    pub const ZERO: Self = Self(0.0);

    /// `seconds` seconds, or `None` if that is negative or not finite.
    #[must_use]
    pub fn new(seconds: f64) -> Option<Self> {
        (seconds.is_finite() && seconds >= 0.0).then_some(Self(seconds))
    }

    /// `milliseconds` thousandths of a second.
    #[must_use]
    pub const fn milliseconds(milliseconds: u32) -> Self {
        Self(milliseconds as f64 / 1000.0)
    }

    /// The number of seconds.
    #[must_use]
    pub const fn get(self) -> f64 {
        self.0
    }

    /// This much time and `other` together.
    #[must_use]
    pub fn plus(self, other: Self) -> Self {
        Self(self.0 + other.0)
    }

    /// The time from `earlier` to this, or none if `earlier` is later.
    #[must_use]
    pub fn since(self, earlier: Self) -> Self {
        Self((self.0 - earlier.0).max(0.0))
    }
}

impl fmt::Display for Seconds {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}s", self.0)
    }
}

/// How many frames a second a film has.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct FrameRate(NonZeroU32);

impl FrameRate {
    /// Sixty frames a second.
    pub const SIXTY: Self = Self(NonZeroU32::new(60).expect("sixty"));

    /// `frames` frames a second.
    #[must_use]
    pub const fn new(frames: NonZeroU32) -> Self {
        Self(frames)
    }

    /// The frames a second.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }

    /// The moment frame `frame` is shown.
    #[must_use]
    pub fn time(self, frame: FrameIndex) -> Seconds {
        Seconds(f64::from(frame.get()) / f64::from(self.get()))
    }

    /// The time one frame is shown.
    #[must_use]
    pub fn frame_time(self) -> Seconds {
        Seconds(1.0 / f64::from(self.get()))
    }

    /// The number of frames in `length`, rounded to the nearest.
    #[must_use]
    pub fn frames_in(self, length: Seconds) -> u32 {
        // A storyboard's times are far below 2^32 frames.
        let frames = (length.get() * f64::from(self.get())).round();
        if frames >= f64::from(u32::MAX) { u32::MAX } else { frames as u32 }
    }
}

impl fmt::Display for FrameRate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}fps", self.0)
    }
}

/// The number of a frame in a film, counted from 0.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct FrameIndex(u32);

impl FrameIndex {
    /// The first frame.
    pub const FIRST: Self = Self(0);

    /// Frame number `index`.
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    /// The number.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// The frame after this one.
    #[must_use]
    pub const fn next(self) -> Self {
        Self(self.0 + 1)
    }
}

impl fmt::Display for FrameIndex {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "frame {}", self.0)
    }
}

/// How far a motion that runs from `start` for `length` has come at
/// `now`, from 0 to 1, eased as `easing` says. A motion of no length is
/// done from its start on.
#[must_use]
pub fn progress(now: Seconds, start: Seconds, length: Seconds, easing: Easing) -> f64 {
    if now.get() < start.get() {
        return 0.0;
    }
    if length.get() <= 0.0 {
        return 1.0;
    }
    easing.apply((now.get() - start.get()) / length.get())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_is_shown_at_its_number_over_the_rate() {
        assert_eq!(FrameRate::SIXTY.time(FrameIndex::new(90)).get(), 1.5);
        assert_eq!(FrameRate::SIXTY.frames_in(Seconds::new(30.0).unwrap()), 1800);
    }

    #[test]
    fn negative_and_endless_times_are_refused() {
        assert_eq!(Seconds::new(-0.5), None);
        assert_eq!(Seconds::new(f64::NAN), None);
        assert_eq!(Seconds::new(f64::INFINITY), None);
        assert!(Seconds::new(0.0).is_some());
    }

    #[test]
    fn a_motion_is_still_before_it_starts_and_done_after_it_ends() {
        let second = |value| Seconds::new(value).unwrap();
        assert_eq!(progress(second(0.5), second(1.0), second(2.0), Easing::Linear), 0.0);
        assert_eq!(progress(second(2.0), second(1.0), second(2.0), Easing::Linear), 0.5);
        assert_eq!(progress(second(9.0), second(1.0), second(2.0), Easing::Linear), 1.0);
        assert_eq!(progress(second(1.0), second(1.0), Seconds::ZERO, Easing::Linear), 1.0);
    }
}
