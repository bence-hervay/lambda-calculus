//! When a frame falls for a layer: the time it shows, how far its
//! reduction has gone by then, where on the frame it is, and which camera
//! key looks at it.

use super::{LayerState, Pass, Slot, WATCHABLE, source_failed};
use crate::director::FilmError;
use crate::director::card::{Widest, replayed};
use crate::raster::ScreenRect;
use crate::schedule::{Key, Moment, Schedule};
use crate::storyboard::{CameraTarget, Film, Layer, Motion, StepStyle, Storyboard};
use crate::time::{Seconds, progress};

use super::place::flown_to;

/// When a frame falls for a layer, and how far its reduction has gone.
pub(super) struct FrameTime {
    /// The time of the shot.
    pub(super) real: Seconds,
    /// The time the layer shows: a card that replays shows its own.
    pub(super) local: Seconds,
    /// How much of what a card shows inside its frame but its title shows.
    pub(super) inside: f32,
    /// The widest writing of the film's cards, its counts as much as they
    /// are written.
    pub(super) widest: Widest,
    /// The frame of the layer, counted from when it appears.
    pub(super) frame: u32,
    /// Where its schedule is.
    pub(super) moment: Moment,
    /// The steps its schedule has reached.
    pub(super) reached: u64,
    /// The state shown, from the start of the reduction.
    pub(super) state: u64,
    /// Whether the reduction keeps every state, or one at a time.
    pub(super) keeps_states: bool,
    /// Whether the layer has appeared.
    pub(super) appeared: bool,
}

/// Where a layer is on the frame, and what its camera looks at.
pub(super) struct Placement {
    /// Its rectangle of the frame.
    pub(super) rectangle: ScreenRect,
    /// How far through its flight it is, if it flies.
    pub(super) flown: Option<f64>,
    /// The camera key in force.
    pub(super) key: usize,
    /// The first of the keys whose views make the frame's: the last that
    /// has arrived, and each after it still taking over from the one
    /// before.
    pub(super) chain: usize,
    /// The mark the key looks at, if it looks at one.
    pub(super) mark: Option<usize>,
}

/// Everything a layer works out about a frame before it looks and draws.
pub(super) struct Frame {
    pub(super) time: FrameTime,
    pub(super) place: Placement,
    /// The motion a step is shown in, if it is shown in one.
    pub(super) motion: Option<Motion>,
    /// Whether the step is slow enough to watch, or carries colours.
    pub(super) watchable: bool,
    pub(super) pass: Pass,
    pub(super) film: Film,
}

impl FrameTime {
    /// Counts the `counted` steps of its schedule as shown, once the layer
    /// has appeared.
    pub(super) fn count(&self, slot: &mut Slot, counted: u64) {
        if self.appeared {
            slot.shown = slot.shown.max(slot.base + counted);
        }
    }
}

/// Whether the camera key `index` of `layer` is still taking over at
/// `local`.
pub(super) fn taking_over(layer: &Layer, index: usize, local: Seconds) -> bool {
    let other = &layer.cameras[index];
    local.get() < other.at.get() + other.over.get()
}

impl LayerState {
    /// The time `local` of the shot as the layer shows it, and how far its
    /// schedule, made on its first frame, has taken its reduction.
    pub(super) fn time(
        &mut self,
        layer: &Layer,
        slot: &mut Slot,
        storyboard: &Storyboard,
        local: Seconds,
    ) -> Result<FrameTime, FilmError> {
        let film = storyboard.film;
        // A card that replays shows its own time over and over: everything
        // inside its frame but its title is at the time it shows, and
        // fades as it says; where it is, and how much of it shows, is at
        // the time of the shot.
        let real = local;
        let (local, inside) =
            layer.card.as_ref().map_or((local, 1.0), |card| replayed(card, local, film.tempo));
        // A card writes its counts until it first moves, and they fade out
        // as it does.
        let widest =
            self.widest.counting(layer.moves.first().map_or(1.0, |first| {
                1.0 - progress(real, first.at, first.over, film.tempo.easing)
            }));
        if slot.base_shot != Some(layer.shot) {
            slot.base = slot.shown;
            slot.base_shot = Some(layer.shot);
        }
        if self.schedule.is_none() {
            self.schedule = Some(Self::schedule(layer, slot, storyboard, &mut self.steps)?);
        }
        let frame = film.rate.frames_in(local.since(layer.appearance.enter));
        let schedule = self.schedule.as_ref().expect("made above");
        let (moment, reached) = (schedule.at(frame), schedule.reached(frame));
        // A reduction that keeps one state at a time cuts from one to the
        // next where a mix would be half way.
        let keeps_states = slot.reduction.keeps_states();
        let moment = if keeps_states {
            moment
        } else {
            Moment { state: moment.counted(), towards_next: 0.0, ..moment }
        };
        let state = slot.base + moment.state;
        // A layer counts what it shows once it has appeared.
        let appeared = real >= layer.appearance.enter;
        Ok(FrameTime {
            real,
            local,
            inside,
            widest,
            frame,
            moment,
            reached,
            state,
            keeps_states,
            appeared,
        })
    }

    /// The schedule of `layer`'s reduction, its steps counted from where
    /// its shot starts and from when it appears; `steps` is set to the
    /// steps it takes.
    fn schedule(
        layer: &Layer,
        slot: &mut Slot,
        storyboard: &Storyboard,
        steps: &mut Option<u64>,
    ) -> Result<Schedule, FilmError> {
        let film = storyboard.film;
        let shot = &storyboard.shots[layer.shot.0];
        let failed = source_failed(layer);
        // Its steps count from when it appears.
        let shown_for = shot.length.since(layer.appearance.enter);
        let total = slot.reduction.total().map_err(&failed)?;
        let remaining = total.saturating_sub(slot.base);
        *steps = Some(remaining);
        if layer.beats.is_empty() {
            return Schedule::new(layer.steps, layer.fade, shown_for, film.rate, Some(remaining))
                .map_err(|error| FilmError::Schedule { layer: layer.name.clone(), error });
        }
        let mut keys = Vec::with_capacity(layer.beats.len());
        for beat in &layer.beats {
            let position = slot.reduction.position(&beat.position).map_err(&failed)?;
            keys.push(Key {
                at: beat.at.since(layer.appearance.enter),
                position: position.saturating_sub(slot.base),
                pace: beat.pace,
            });
        }
        Ok(Schedule::keyed(&keys, layer.fade, shown_for, film.rate, Some(remaining)))
    }

    /// Where the layer is on the frame at `time`, flying onto `landing` if
    /// it flies and that is known, and the camera key that looks at it;
    /// its reduction taken as far as the frame shows, and the step after.
    pub(super) fn place(
        &mut self,
        layer: &Layer,
        slot: &mut Slot,
        storyboard: &Storyboard,
        time: &FrameTime,
        landing: Option<ScreenRect>,
    ) -> Result<Placement, FilmError> {
        // A step in motion also looks at the step after it, whose parts
        // light up as it settles.
        let ahead = u64::from(time.keeps_states)
            * if matches!(layer.style, StepStyle::Move(_)) { 2 } else { 1 };
        slot.reduction.reach(time.state + ahead).map_err(source_failed(layer))?;
        // A layer in flight moves and shrinks from its place onto the
        // region it flies to.
        if landing.is_some() {
            self.landing = landing;
        }
        let real = time.real;
        let flown = layer.fly.map(|flight| progress(real, flight.at, flight.over, flight.easing));
        let rectangle = match (flown, self.landing) {
            (Some(amount), Some(to)) if amount > 0.0 => {
                flown_to(Self::rectangle(layer, storyboard, real), to, amount)
            }
            _ => Self::rectangle(layer, storyboard, real),
        };
        let local = time.local;
        let key = layer.cameras.iter().rposition(|key| key.at <= local).unwrap_or(0);
        let mark = match &layer.cameras[key].target {
            CameraTarget::Whole | CameraTarget::Regions(_) | CameraTarget::Display => None,
            CameraTarget::Mark(name) => layer.marks.iter().position(|mark| &mark.name == name),
        };
        let mut chain = key;
        while chain > 0 && taking_over(layer, chain, local) {
            chain -= 1;
        }
        Ok(Placement { rectangle, flown, key, chain, mark })
    }

    /// The motion a step of `layer` at `moment` is shown in, if any, and
    /// whether it is watched: slow enough, or carrying a card's colours.
    pub(super) fn motion(&self, layer: &Layer, moment: &Moment) -> (Option<Motion>, bool) {
        // A step slow enough to watch moves, and so does a state held
        // still, unless its tree is too large to follow.
        let watchable = moment.step_length.get() >= WATCHABLE;
        let standing = moment.step_length.get() == 0.0;
        // A card's words stand for parts of its term, whose colours are
        // carried through every step, shown in motion however quick.
        let carrying = self.step_colours.carried.is_some();
        let watchable = watchable || (carrying && !standing);
        let motion = match layer.style {
            StepStyle::Move(motion) if watchable || standing => Some(motion),
            StepStyle::Move(_) | StepStyle::Fade => None,
        };
        (motion, watchable)
    }
}
