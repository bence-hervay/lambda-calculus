//! How far a reduction has gone at each frame of a shot.

use std::fmt;

use crate::storyboard::{Fade, Pace, StepsSpec};
use crate::time::{FrameRate, Seconds};

/// What a layer shows of its reduction at one frame: the state after so
/// many beta-steps, how far it has gone into the step to the next, and
/// how the two are mixed if the step is shown as a fade.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Moment {
    /// The beta-steps from the start of the shot.
    pub state: u64,
    /// How much of the next state is mixed in, from 0 to 1.
    pub towards_next: f32,
    /// From 0, the marks of what the last step made, to 1, the marks of
    /// what the next will take apart.
    pub settled: f32,
    /// How far into the step to the next state, from 0 to 1.
    pub within: f32,
    /// How long that step lasts, at the pace of this moment; no time when
    /// the reduction stands still.
    pub step_length: Seconds,
}

impl Moment {
    /// The beta-steps to count for it: the next state's once it is the
    /// greater part of the mix.
    #[must_use]
    pub fn counted(self) -> u64 {
        self.state + u64::from(self.towards_next >= 0.5)
    }
}

/// Why a schedule cannot be made.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ScheduleError {
    /// A schedule that fills the shot to the normal form, of a reduction
    /// whose length is not known.
    LengthUnknown,
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthUnknown => formatter
                .write_str("steps fill needs the length of the reduction, and it is not known"),
        }
    }
}

impl std::error::Error for ScheduleError {}

/// The moments of every frame of a shot.
#[derive(Clone, Debug)]
pub struct Schedule {
    moments: Vec<Moment>,
    /// For each frame, the most beta-steps counted at it or before.
    reached: Vec<u64>,
}

/// A place a reduction is at, at a time: what a beat of a storyboard
/// comes to once its place is known.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Key {
    /// The time, from the start of the schedule.
    pub at: Seconds,
    /// The beta-steps.
    pub position: u64,
    /// How the reduction goes there from the key before.
    pub pace: Pace,
}

/// The beta-steps gone, and the part of the next, `elapsed` seconds into
/// steps the first of which takes `first` and whose rate doubles every
/// `double`: `(2^(t / double) − 1) / (2^(first / double) − 1)`, which is 1
/// at `first` and grows without end, ever quicker.
fn exponential(elapsed: f64, first: Seconds, double: Seconds) -> f64 {
    let (first, double) = (first.get(), double.get());
    ((elapsed / double).exp2() - 1.0) / ((first / double).exp2() - 1.0)
}

/// How positions in beta-steps, frame by frame, are made moments.
struct Pacing {
    fade: Fade,
    frame_time: f64,
    last: u64,
}

impl Pacing {
    fn still(&self, state: u64) -> Moment {
        Moment {
            state: state.min(self.last),
            towards_next: 0.0,
            settled: 1.0,
            within: 0.0,
            step_length: Seconds::ZERO,
        }
    }

    /// A position in beta-steps, gone on at `pace` beta-steps a frame.
    fn mixed(&self, position: f64, pace: f64) -> Moment {
        // Positions are far below 2^53 beta-steps.
        let state = position.floor() as u64;
        if state >= self.last {
            return self.still(self.last);
        }
        let fraction = position - position.floor();
        let fade = self.fade;
        let towards_next =
            if fade.length.get() > 0.0 { fade.easing.apply(fraction) as f32 } else { 0.0 };
        let step_length = if pace > 0.0 { self.frame_time / pace } else { 0.0 };
        Moment {
            state,
            towards_next,
            settled: 1.0,
            within: fraction as f32,
            step_length: Seconds::new(step_length).unwrap_or(Seconds::ZERO),
        }
    }

    /// The moments of positions given frame by frame.
    fn paced(&self, positions: &[f64]) -> Vec<Moment> {
        (0..positions.len())
            .map(|frame| {
                let pace = match positions.get(frame + 1) {
                    Some(next) => next - positions[frame],
                    None if frame > 0 => positions[frame] - positions[frame - 1],
                    None => 0.0,
                };
                self.mixed(positions[frame], pace)
            })
            .collect()
    }
}

/// The part of the time a state is shown in which its marks turn from
/// those of its arrival to those of its departure.
const SETTLING: f64 = 0.3;

impl Schedule {
    /// The schedule `steps` says for a shot of `length` at `rate`, states
    /// mixed as `fade` says, of a reduction of `total` beta-steps if that
    /// is known; no moment goes past it.
    ///
    /// # Errors
    ///
    /// Fails if `steps` fills the shot and `total` is not known.
    pub fn new(
        steps: StepsSpec,
        fade: Fade,
        length: Seconds,
        rate: FrameRate,
        total: Option<u64>,
    ) -> Result<Self, ScheduleError> {
        let frames = rate.frames_in(length).max(1);
        let frame_time = rate.frame_time().get();
        let last = total.unwrap_or(u64::MAX);
        let pacing = Pacing { fade, frame_time, last };
        let still = |state: u64| pacing.still(state);
        let paced = |positions: Vec<f64>| pacing.paced(&positions);
        let moments = match steps {
            StepsSpec::Hold => vec![still(0); frames as usize + 1],
            StepsSpec::Each(interval) => (0..=frames)
                .map(|frame| {
                    let time = f64::from(frame) * frame_time;
                    let interval = interval.get();
                    let state = (time / interval).floor();
                    let into = time - state * interval;
                    let state = state as u64;
                    if state >= last {
                        return still(last);
                    }
                    let fading = fade.length.get().min(interval);
                    let towards_next = if fading > 0.0 && into > interval - fading {
                        fade.easing.apply((into - (interval - fading)) / fading) as f32
                    } else {
                        0.0
                    };
                    let settling = (SETTLING * interval).min(interval - fading).max(1e-9);
                    let settled = (into / settling).clamp(0.0, 1.0) as f32;
                    let within = (into / interval) as f32;
                    let step_length = Seconds::new(interval).unwrap_or(Seconds::ZERO);
                    Moment { state, towards_next, settled, within, step_length }
                })
                .collect(),
            StepsSpec::PerFrame(steps) => {
                (0..=frames).map(|frame| still(steps.saturating_mul(u64::from(frame)))).collect()
            }
            StepsSpec::Ramp { from, to, easing } => {
                let mut position = 0.0f64;
                let mut positions = Vec::with_capacity(frames as usize + 1);
                for frame in 0..=frames {
                    positions.push(position);
                    let amount = easing.apply(f64::from(frame) / f64::from(frames));
                    let rate = if from > 0.0 && to > 0.0 {
                        from * (to / from).powf(amount)
                    } else {
                        from + (to - from) * amount
                    };
                    position += rate.max(0.0);
                }
                paced(positions)
            }
            StepsSpec::Fill { easing, over } => {
                let total = total.ok_or(ScheduleError::LengthUnknown)?;
                let filling =
                    over.map_or(frames, |over| rate.frames_in(over).clamp(1, frames.max(1)));
                paced(
                    (0..=frames)
                        .map(|frame| {
                            let amount = f64::from(frame.min(filling)) / f64::from(filling);
                            easing.apply(amount) * total as f64
                        })
                        .collect(),
                )
            }
        };
        Ok(Self::of(moments))
    }

    /// The schedule that goes through `keys`, in order of their times,
    /// for `length` at `rate`, states mixed as `fade` says, of a reduction
    /// of `total` beta-steps if that is known: at each key's position at
    /// its time, eased between, before the first at the first's and after
    /// the last at the last's.
    #[must_use]
    pub fn keyed(
        keys: &[Key],
        fade: Fade,
        length: Seconds,
        rate: FrameRate,
        total: Option<u64>,
    ) -> Self {
        let frames = rate.frames_in(length).max(1);
        let frame_time = rate.frame_time().get();
        let pacing = Pacing { fade, frame_time, last: total.unwrap_or(u64::MAX) };
        let positions: Vec<f64> = (0..=frames)
            .map(|frame| {
                let time = f64::from(frame) * frame_time;
                let after = keys.partition_point(|key| key.at.get() <= time);
                match (after.checked_sub(1).map(|before| keys[before]), keys.get(after).copied()) {
                    (Some(from), Some(to)) => {
                        let elapsed = time - from.at.get();
                        let (start, end) = (from.position as f64, to.position as f64);
                        match to.pace {
                            Pace::Eased(easing) => {
                                let span = (to.at.get() - from.at.get()).max(f64::MIN_POSITIVE);
                                start + (end - start) * easing.apply(elapsed / span)
                            }
                            // Step after step, up or down, and held at the
                            // later key's place once there.
                            Pace::Exponential { first, double } => {
                                let gone =
                                    exponential(elapsed, first, double).min((end - start).abs());
                                start + gone.copysign(end - start)
                            }
                        }
                    }
                    (Some(key), None) | (None, Some(key)) => key.position as f64,
                    (None, None) => 0.0,
                }
            })
            .collect();
        Self::of(pacing.paced(&positions))
    }

    fn of(moments: Vec<Moment>) -> Self {
        let reached = moments
            .iter()
            .scan(0, |most, moment| {
                *most = moment.counted().max(*most);
                Some(*most)
            })
            .collect();
        Self { moments, reached }
    }

    /// The most beta-steps counted at frame `frame` or before it: a
    /// reduction shown again from its start has still been as far.
    #[must_use]
    pub fn reached(&self, frame: u32) -> u64 {
        let last = self.reached.len() - 1;
        self.reached[(frame as usize).min(last)]
    }

    /// The moment of frame `frame` of the shot; past its end, the last.
    #[must_use]
    pub fn at(&self, frame: u32) -> Moment {
        let last = self.moments.len() - 1;
        self.moments[(frame as usize).min(last)]
    }

    /// The greatest state any frame shows, the next state of a mix
    /// included.
    #[must_use]
    pub fn reach(&self) -> u64 {
        self.moments
            .iter()
            .map(|moment| moment.state + u64::from(moment.towards_next > 0.0))
            .max()
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::time::Easing;

    fn seconds(value: f64) -> Seconds {
        Seconds::new(value).unwrap()
    }

    const NO_FADE: Fade = Fade { length: Seconds::ZERO, easing: Easing::Linear };

    #[test]
    fn a_step_every_interval_fades_into_the_next_at_its_end() {
        let fade = Fade { length: seconds(0.5), easing: Easing::Linear };
        let schedule = Schedule::new(
            StepsSpec::Each(seconds(1.0)),
            fade,
            seconds(4.0),
            FrameRate::SIXTY,
            Some(3),
        )
        .unwrap();
        assert_eq!(schedule.at(0).state, 0);
        assert_eq!(schedule.at(0).settled, 0.0);
        assert_eq!(schedule.at(30).towards_next, 0.0);
        assert!((schedule.at(45).towards_next - 0.5).abs() < 1e-6);
        assert_eq!(schedule.at(60).state, 1);
        assert_eq!(schedule.at(60).towards_next, 0.0);
        assert!((schedule.at(45).within - 0.75).abs() < 1e-6);
        assert_eq!(schedule.at(45).step_length.get(), 1.0);
        // At the normal form it stays.
        let still = Moment {
            state: 3,
            towards_next: 0.0,
            settled: 1.0,
            within: 0.0,
            step_length: Seconds::ZERO,
        };
        assert_eq!(schedule.at(200), still);
        assert_eq!(schedule.reach(), 3);
    }

    #[test]
    fn a_fill_reaches_the_normal_form_at_the_end_of_the_shot() {
        let schedule = Schedule::new(
            StepsSpec::Fill { easing: Easing::EaseInOut, over: None },
            NO_FADE,
            seconds(2.0),
            FrameRate::SIXTY,
            Some(1000),
        )
        .unwrap();
        assert_eq!(schedule.at(0).state, 0);
        assert_eq!(schedule.at(120).state, 1000);
        assert!(schedule.at(60).state > 400 && schedule.at(60).state < 600);
        let unknown = Schedule::new(
            StepsSpec::Fill { easing: Easing::Linear, over: None },
            NO_FADE,
            seconds(2.0),
            FrameRate::SIXTY,
            None,
        );
        assert_eq!(unknown.unwrap_err(), ScheduleError::LengthUnknown);
        // A fill over part of the shot holds the normal form after it.
        let early = Schedule::new(
            StepsSpec::Fill { easing: Easing::Linear, over: Some(seconds(1.0)) },
            NO_FADE,
            seconds(2.0),
            FrameRate::SIXTY,
            Some(600),
        )
        .unwrap();
        assert_eq!(early.at(30).state, 300);
        assert_eq!(early.at(60).state, 600);
        assert_eq!(early.at(90).state, 600);
    }

    #[test]
    fn a_keyed_schedule_goes_through_its_keys_and_holds_outside_them() {
        let key = |at: f64, position: u64| Key {
            at: seconds(at),
            position,
            pace: Pace::Eased(Easing::Linear),
        };
        let keys = [key(0.5, 100), key(1.0, 400), key(1.5, 400)];
        let schedule = Schedule::keyed(&keys, NO_FADE, seconds(2.0), FrameRate::SIXTY, Some(1000));
        assert_eq!(schedule.at(0).state, 100);
        assert_eq!(schedule.at(30).state, 100);
        assert_eq!(schedule.at(45).state, 250);
        assert_eq!(schedule.at(60).state, 400);
        assert_eq!(schedule.at(119).state, 400);
        // Ten beta-steps a frame between the first two keys.
        assert!((schedule.at(40).step_length.get() * 60.0 - 0.1).abs() < 1e-9);
        assert_eq!(schedule.at(90).step_length, Seconds::ZERO);
    }

    #[test]
    fn a_reduction_shown_again_has_still_reached_as_far_as_it_went() {
        let key = |at: f64, position: u64| Key {
            at: seconds(at),
            position,
            pace: Pace::Eased(Easing::Linear),
        };
        let keys = [key(0.0, 0), key(0.5, 300), key(0.6, 0), key(1.5, 300)];
        let schedule = Schedule::keyed(&keys, NO_FADE, seconds(2.0), FrameRate::SIXTY, Some(300));
        assert_eq!((schedule.at(15).state, schedule.reached(15)), (150, 150));
        assert_eq!((schedule.at(36).state, schedule.reached(36)), (0, 300));
        assert_eq!((schedule.at(60).state, schedule.reached(60)), (133, 300));
        assert_eq!(schedule.reached(1000), 300);
    }

    #[test]
    fn a_ramp_adds_its_steps_frame_by_frame() {
        let ramp = StepsSpec::Ramp { from: 10.0, to: 10.0, easing: Easing::Linear };
        let schedule = Schedule::new(ramp, NO_FADE, seconds(1.0), FrameRate::SIXTY, None).unwrap();
        assert_eq!(schedule.at(6).state, 60);
        let up = StepsSpec::Ramp { from: 1.0, to: 1000.0, easing: Easing::Linear };
        let schedule = Schedule::new(up, NO_FADE, seconds(1.0), FrameRate::SIXTY, None).unwrap();
        let early = schedule.at(10).state - schedule.at(9).state;
        let late = schedule.at(60).state - schedule.at(59).state;
        assert!(late > 100 * early.max(1), "{early} {late}");
        // A slow ramp knows how long each step lasts and how far into it
        // a frame is.
        let slow = StepsSpec::Ramp { from: 0.1, to: 0.1, easing: Easing::Linear };
        let schedule = Schedule::new(slow, NO_FADE, seconds(1.0), FrameRate::SIXTY, None).unwrap();
        assert_eq!(schedule.at(15).state, 1);
        assert!((schedule.at(15).within - 0.5).abs() < 1e-5);
        assert!((schedule.at(15).step_length.get() - 10.0 / 60.0).abs() < 1e-9);
    }

    #[test]
    fn steps_a_frame_and_holding_are_plain() {
        let schedule = Schedule::new(
            StepsSpec::PerFrame(7),
            NO_FADE,
            seconds(1.0),
            FrameRate::SIXTY,
            Some(50),
        )
        .unwrap();
        assert_eq!(schedule.at(3).state, 21);
        assert_eq!(schedule.at(30).state, 50);
        let held =
            Schedule::new(StepsSpec::Hold, NO_FADE, seconds(1.0), FrameRate::SIXTY, None).unwrap();
        assert_eq!(held.at(59).state, 0);
    }

    #[test]
    fn an_exponential_pace_takes_its_first_step_in_its_time_and_quickens_to_its_key() {
        let (first, double) = (seconds(3.0), seconds(1.4));
        // `n` steps take `double · log2(1 + n · (2^(first / double) − 1))`.
        let time = |steps: f64| {
            double.get() * (1.0 + steps * ((first.get() / double.get()).exp2() - 1.0)).log2()
        };
        assert!((time(1.0) - 3.0).abs() < 1e-12);
        for steps in [1.0, 6.0, 154.0, 4924.0] {
            assert!((exponential(time(steps), first, double) - steps).abs() < 1e-9, "{steps}");
        }
        // Each step quicker than the one before.
        let lengths: Vec<f64> =
            (0..12).map(|step| time(f64::from(step + 1)) - time(f64::from(step))).collect();
        assert!((lengths[0] - 3.0).abs() < 1e-12);
        assert!(lengths.windows(2).all(|pair| pair[1] < pair[0]), "{lengths:?}");
        // Through keys: from 2 s, the six steps of 3 + 5 done by 2 s plus
        // their time, and held there until the key at 10 s.
        let keys = [
            Key { at: seconds(2.0), position: 0, pace: Pace::Eased(Easing::Linear) },
            Key { at: seconds(10.0), position: 6, pace: Pace::Exponential { first, double } },
        ];
        let schedule = Schedule::keyed(&keys, NO_FADE, seconds(12.0), FrameRate::SIXTY, Some(6));
        let positions: Vec<f64> = (0..=720)
            .map(|frame| {
                let moment = schedule.at(frame);
                moment.state as f64 + f64::from(moment.within)
            })
            .collect();
        assert!(positions.windows(2).all(|pair| pair[1] >= pair[0]));
        // The first step from 2 s to 5 s, half way through it at 3.5 s, as
        // far as the pace says.
        let at = |seconds: f64| positions[(seconds * 60.0).round() as usize];
        assert_eq!(schedule.at(120).state, 0);
        assert!((at(3.5) - exponential(1.5, first, double)).abs() < 1e-6);
        // The second step begins: at the pace of that moment a step takes
        // longer than the second will, the pace quickening, and less than
        // the first.
        assert_eq!(schedule.at(300).state, 1);
        let second = schedule.at(300).step_length.get();
        assert!(second > time(2.0) - time(1.0) && second < 3.0, "{second}");
        // All six by `time(6)` after the start, and held there.
        let done = 2.0 + time(6.0);
        assert!(at(done - 0.1) < 6.0);
        assert_eq!(schedule.at(((done + 0.02) * 60.0).ceil() as u32).state, 6);
        assert_eq!(schedule.at(599).state, 6);
        // A key whose time comes before the pace gets there is there at its
        // time all the same.
        let short = [keys[0], Key { at: seconds(3.0), ..keys[1] }];
        let cut = Schedule::keyed(&short, NO_FADE, seconds(4.0), FrameRate::SIXTY, Some(6));
        assert_eq!(cut.at(179).state, 0);
        assert_eq!(cut.at(180).state, 6);
    }

    #[test]
    fn a_smooth_pace_starts_and_ends_at_rest_and_is_at_its_key_at_its_time() {
        // The 154 steps of 2048 + 2056 from 2 s to 14.7 s, one smoothstep.
        let keys = [
            Key { at: seconds(2.0), position: 0, pace: Pace::Eased(Easing::Linear) },
            Key { at: seconds(14.7), position: 154, pace: Pace::Eased(Easing::Smooth) },
        ];
        let schedule = Schedule::keyed(&keys, NO_FADE, seconds(16.0), FrameRate::SIXTY, Some(154));
        let position = |frame: u32| {
            let moment = schedule.at(frame);
            moment.state as f64 + f64::from(moment.within)
        };
        let (start, end) = (120, 882);
        let positions: Vec<f64> = (0..=960).map(position).collect();
        // Never back, at its start and its end at their times, exactly.
        assert!(positions.windows(2).all(|pair| pair[1] >= pair[0]));
        assert_eq!(position(start), 0.0);
        assert_eq!(schedule.at(end).state, 154);
        assert!(position(end - 1) < 154.0);
        assert_eq!(position(960), 154.0);
        // At rest at either end: a frame there goes under a hundredth as far as
        // a frame in the middle, which goes half as far again as the
        // average.
        let gone = |frame: u32| position(frame + 1) - position(frame);
        let middle = gone((start + end) / 2);
        assert!((middle - 1.5 * 154.0 / f64::from(end - start)).abs() < 1e-3, "{middle}");
        assert!(gone(start) < middle / 100.0, "{}", gone(start));
        assert!(gone(end - 1) < middle / 100.0, "{}", gone(end - 1));
        // Halfway at half time.
        assert!((position((start + end) / 2) - 77.0).abs() < 1e-3);
    }
}
