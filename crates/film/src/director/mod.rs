//! The director: frame by frame, every layer's reduction taken as far as
//! its schedule says, its camera moved, its picture drawn, the overlays
//! written, and the frame handed out in sRGB.

mod card;
mod counter;
mod framed;
mod layer;
mod moving;
mod notation;
mod unfolding;

use std::fmt;
use std::rc::Rc;

use lambda_diagram::{Layouter, PixelLimit, Style};
use lambda_library::StandardLibrary;
use lambda_term::{TermId, TermStore};

use self::card::{Counts, Widest};
pub use self::counter::Count;
use self::counter::{Columns, counter_left, counter_tops};
use self::layer::{LayerState, Pass, PendingCaption, Slot, caption_tops, most_bits};
use crate::colour::SrgbTable;
use crate::motion::TreeLimit;
use crate::raster::{Accumulator, Canvas, TextWriter};
use crate::schedule::ScheduleError;
use crate::source::exhibit::exhibit;
use crate::source::{
    MachineSourceOptions, MachineTerm, RecordOptions, RecordedRun, Reduction, RunPage, RunTerm,
    RunTermOptions, SourceError, StepLimit, SteppedTerm, read_term,
};
use crate::storyboard::{
    CopyTint, Counter, Engine, Layer, LayerIndex, MarkRule, RunIndex, RunView, ShotIndex,
    SourceSpec, StepStyle, Storyboard,
};
use crate::time::{FrameIndex, Seconds, progress};

/// The most pixels a picture drawn whole may have: two bytes a pixel are
/// held while it is labelled.
pub const PICTURE_LIMIT: PixelLimit = PixelLimit::pixels(1 << 25);

/// The most positions a state of a card's reduction may have to be shown
/// in motion, its colours carried.
const CARD_TREE_LIMIT: TreeLimit = TreeLimit::positions(1 << 22);

/// How the reader that samples a run's term around each frame reads it: a
/// frame's term as large as the frame's reader allows, in a store let go
/// at a quarter of its size, as it only measures the terms it reads.
const SAMPLER_OPTIONS: RunTermOptions =
    RunTermOptions { store: RunTermOptions::DEFAULT.store / 4, ..RunTermOptions::DEFAULT };

/// How a director makes what it needs before the first frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct DirectorOptions<'a> {
    /// A directory of saved runs, which each run is read from if it was
    /// saved there, and saved in once made if it was not.
    pub saved_runs: Option<&'a std::path::Path>,
}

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

/// The reduction of `term` in `store` by `engine`.
fn reduction(store: TermStore, term: TermId, engine: Engine) -> Result<Reduction, SourceError> {
    Ok(match engine {
        Engine::Stepper(strategy) => {
            Reduction::Stepped(Box::new(SteppedTerm::of(store, term, strategy, StepLimit::DEFAULT)))
        }
        Engine::Machine(copied_values) => {
            let options = MachineSourceOptions { copied_values, ..MachineSourceOptions::DEFAULT };
            let machine = MachineTerm::new(store, term, options)?;
            Reduction::Machine(Box::new(machine))
        }
    })
}

/// How the director goes through a frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Going {
    /// Drawing it.
    Draw,
    /// Not drawing it.
    Skip,
    /// Not drawing it, on the way to a frame of shot `shot`.
    Seek { shot: usize },
}

/// Makes the frames of a storyboard, one after another.
pub struct Director {
    storyboard: Storyboard,
    /// The runs its layers show, as they were made.
    runs: Vec<Rc<RecordedRun>>,
    slots: Vec<Slot>,
    layers: Vec<LayerState>,
    canvas: Canvas,
    accumulator: Accumulator,
    layouter: Layouter,
    text: TextWriter,
    srgb: SrgbTable,
    bytes: Vec<u8>,
    next: FrameIndex,
    /// The captions on regions of the frame being made.
    captions: Vec<PendingCaption>,
}

impl fmt::Debug for Director {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Director")
            .field("layers", &self.layers.len())
            .field("next", &self.next)
            .finish_non_exhaustive()
    }
}

impl Director {
    /// The director of `storyboard`: every term read, every mark's term
    /// found.
    ///
    /// # Errors
    ///
    /// Fails if a term cannot be read.
    pub fn new(storyboard: Storyboard) -> Result<Self, FilmError> {
        Self::new_with(storyboard, DirectorOptions::default())
    }

    /// The director of `storyboard` as [`new`](Self::new) makes it, its
    /// runs recorded as `options` says.
    ///
    /// # Errors
    ///
    /// Fails if a term cannot be read.
    pub fn new_with(
        storyboard: Storyboard,
        options: DirectorOptions<'_>,
    ) -> Result<Self, FilmError> {
        let record = RecordOptions { saved_runs: options.saved_runs };
        let needs_library = storyboard.layers.iter().any(|layer| {
            matches!(layer.source, SourceSpec::Term { .. } | SourceSpec::Exhibit { .. })
        });
        let mut standard = needs_library.then(StandardLibrary::new);
        // Each run is made once, when the first layer that shows it needs it.
        let mut runs: Vec<Option<Rc<RecordedRun>>> = vec![None; storyboard.runs.len()];
        let mut slots = Vec::new();
        let mut layers: Vec<LayerState> = Vec::new();
        for (index, layer) in storyboard.layers.iter().enumerate() {
            let failed = |error| FilmError::Source { layer: layer.name.clone(), error };
            // How many arguments the component of the term is applied to,
            // if it is known.
            let mut arguments = None;
            // The display its term reduces to, if it unfolds into its
            // screen, and the interleaved display, if it draws on one.
            let mut screen = None;
            let mut interleaved = None;
            // A second reader of its run's term, if its camera settles.
            let mut sampler_made = None;
            let reduction = match &layer.source {
                SourceSpec::Term { text, engine } => {
                    let library = &standard.as_ref().expect("loaded for a term").library;
                    let mut store = library.store().clone();
                    let term = read_term(text, &mut store, library).map_err(failed)?;
                    Some(reduction(store, term, *engine).map_err(failed)?)
                }
                SourceSpec::Exhibit { name, engine } => {
                    let StandardLibrary { library, components } =
                        standard.as_mut().expect("loaded for an exhibit");
                    let exhibit = exhibit(name).expect("the storyboard names exhibits that exist");
                    let applied = exhibit.linked(components, library);
                    arguments = Some(applied.arguments);
                    screen = exhibit.screen();
                    interleaved = exhibit.interleaved();
                    Some(
                        reduction(library.store().clone(), applied.term, *engine)
                            .map_err(failed)?,
                    )
                }
                SourceSpec::Same(_) => None,
                SourceSpec::Run { run: RunIndex(run), view } => {
                    let recorded = match &runs[*run] {
                        Some(recorded) => Rc::clone(recorded),
                        None => {
                            let recorded = Rc::new(
                                RecordedRun::new_with(&storyboard.runs[*run], record)
                                    .map_err(failed)?,
                            );
                            runs[*run] = Some(Rc::clone(&recorded));
                            recorded
                        }
                    };
                    // A camera that settles on the run's term reads it at
                    // the frames around each, ahead of the frame, with a
                    // reader of its own, so that each reads forward.
                    if layer.settle > Seconds::ZERO {
                        let sampler = RunTerm::new(Rc::clone(&recorded), SAMPLER_OPTIONS);
                        sampler_made = Some(Box::new(sampler.map_err(failed)?));
                    }
                    Some(match view {
                        RunView::Term => Reduction::Run(Box::new(
                            RunTerm::new(recorded, RunTermOptions::DEFAULT).map_err(failed)?,
                        )),
                        RunView::Page => {
                            Reduction::Page(Box::new(RunPage::new(recorded).map_err(failed)?))
                        }
                    })
                }
            };
            let slot = match (reduction, &layer.source) {
                (Some(reduction), _) => {
                    // A card carries its colours through states larger than
                    // a step is otherwise followed in.
                    let limit = if layer.card.as_ref().is_some_and(|card| !card.said.is_empty()) {
                        CARD_TREE_LIMIT
                    } else {
                        TreeLimit::DEFAULT
                    };
                    let mut slot = Slot::new(reduction, (arguments, screen, interleaved), limit);
                    slot.sampler = sampler_made.take();
                    slots.push(slot);
                    slots.len() - 1
                }
                (None, SourceSpec::Same(LayerIndex(other))) => layers[*other].slot,
                (None, _) => unreachable!("every other source makes a reduction"),
            };
            let library = standard.as_ref().map(|standard| &standard.library);
            let mut marks: Vec<(MarkRule, Option<TermId>)> = Vec::new();
            for mark in &layer.marks {
                let term = match &mark.rule {
                    MarkRule::Term(text) => {
                        let library = library.expect("loaded for a term");
                        let read = slots[slot].reduction.read(text, library);
                        Some(read.map_err(|error| FilmError::Source {
                            layer: layer.name.clone(),
                            error,
                        })?)
                    }
                    _ => None,
                };
                marks.push((mark.rule.clone(), term));
            }
            let colours = layer.marks.iter().map(|mark| mark.colour).collect();
            let plain = layer.tint.unwrap_or(storyboard.film.plain);
            let copies = match layer.style {
                StepStyle::Move(motion) => motion.copies,
                StepStyle::Fade => CopyTint::Keep,
            };
            layers.push(LayerState::new(index, slot, marks, colours, (plain, copies)));
        }
        // Every card writes its title and counts at the scales at which the
        // widest of the film's fit side by side, so each card is reduced to
        // its end first.
        let mut counted = Vec::new();
        for (layer, state) in storyboard.layers.iter().zip(&layers) {
            let Some(card) = &layer.card else { continue };
            let failed = |error| FilmError::Source { layer: layer.name.clone(), error };
            let slot = &mut slots[state.slot];
            let steps = slot.reduction.total().map_err(failed)?;
            let bits = most_bits(slot).map_err(failed)?;
            counted.push((card, Some(Counts { steps, bits })));
        }
        let widest = Widest::of(counted);
        for state in &mut layers {
            state.widest = widest;
        }
        let size = storyboard.film.size;
        Ok(Self {
            storyboard,
            runs: runs.into_iter().flatten().collect(),
            slots,
            layers,
            canvas: Canvas::new(size),
            accumulator: Accumulator::new(size.width, size.height),
            layouter: Layouter::new(Style::Standard),
            text: TextWriter::unscii_8(),
            srgb: SrgbTable::new(),
            bytes: Vec::new(),
            next: FrameIndex::FIRST,
            captions: Vec::new(),
        })
    }

    /// The runs its layers show, in the order the storyboard writes them,
    /// each with what became of its saved copy.
    pub fn runs(&self) -> impl Iterator<Item = &RecordedRun> {
        self.runs.iter().map(Rc::as_ref)
    }

    /// The storyboard.
    #[must_use]
    pub fn storyboard(&self) -> &Storyboard {
        &self.storyboard
    }

    /// The number of frames of the film.
    #[must_use]
    pub fn frames(&self) -> u32 {
        self.storyboard.film.rate.frames_in(self.storyboard.length())
    }

    /// Goes through frame `frame` without drawing it: the reductions and
    /// the cameras move as if it had been drawn. Frames are gone through
    /// in order, each once.
    ///
    /// # Errors
    ///
    /// Fails if a reduction, a schedule or a picture fails.
    ///
    /// # Panics
    ///
    /// Panics if `frame` is not the next frame.
    pub fn skip(&mut self, frame: FrameIndex) -> Result<(), FilmError> {
        self.advance(frame, Going::Skip)
    }

    /// Goes through every frame before `frame` not gone through yet, as
    /// [`skip`](Self::skip) does, so that `frame` is drawn next as it would
    /// be after them, but for less: a layer of a shot that is over by
    /// `frame` only counts its beta-steps, which is all of it ever shown
    /// again, and so does a card, whose camera is where each frame puts it
    /// and whose motion is made only for the frames drawn.
    ///
    /// # Errors
    ///
    /// Fails if a reduction, a schedule or a picture fails.
    pub fn seek(&mut self, frame: FrameIndex) -> Result<(), FilmError> {
        let shot = self.shot(self.storyboard.film.rate.time(frame));
        while self.next < frame {
            self.advance(self.next, Going::Seek { shot })?;
        }
        Ok(())
    }

    /// The shot `time` is in.
    fn shot(&self, time: Seconds) -> usize {
        self.storyboard.shots.iter().rposition(|shot| shot.start <= time).unwrap_or(0)
    }

    /// Draws frame `frame`: its pixels in sRGB, three bytes a pixel, row
    /// after row. Frames are drawn in order, each once.
    ///
    /// # Errors
    ///
    /// Fails if a reduction, a schedule or a picture fails.
    ///
    /// # Panics
    ///
    /// Panics if `frame` is not the next frame.
    pub fn draw(&mut self, frame: FrameIndex) -> Result<&[u8], FilmError> {
        self.advance(frame, Going::Draw)?;
        self.canvas.encode(&self.srgb, &mut self.bytes);
        Ok(&self.bytes)
    }

    fn advance(&mut self, frame: FrameIndex, going: Going) -> Result<(), FilmError> {
        assert_eq!(frame, self.next, "frames are made in order");
        self.next = frame.next();
        let film = self.storyboard.film;
        let time = film.rate.time(frame);
        let shot = self.shot(time);
        let draw = going == Going::Draw;
        if draw {
            self.canvas.fill(film.background);
        }
        self.captions.clear();
        let start = self.storyboard.shots[shot].start;
        for index in drawing_order(&self.storyboard.layers, time.since(start)) {
            let layer = &self.storyboard.layers[index];
            if layer.shot.0 != shot {
                continue;
            }
            let local = time.since(start);
            // The region a flying layer lands on, from the earlier layer
            // that shows it, drawn first in this frame.
            let landing = layer.fly.and_then(|flight| self.layers[flight.to.0].seen(flight.region));
            let state = &mut self.layers[index];
            let slot = &mut self.slots[state.slot];
            let context = layer::Context {
                storyboard: &self.storyboard,
                layouter: &mut self.layouter,
                accumulator: &mut self.accumulator,
                canvas: &mut self.canvas,
                text: &self.text,
                landing,
                captions: &mut self.captions,
            };
            // A layer not in view is gone through, not drawn.
            let appearance = &layer.appearance;
            let seen = presence(
                local,
                (appearance.enter, appearance.leave),
                appearance.fade,
                film.tempo.easing,
            ) > 0.0;
            let pass = match going {
                Going::Draw if seen => Pass::Draw,
                // A card's camera is where its frame puts it, whatever
                // came before.
                Going::Seek { shot: sought } if layer.shot.0 < sought || layer.card.is_some() => {
                    Pass::Count
                }
                Going::Draw | Going::Skip | Going::Seek { .. } => Pass::Skip,
            };
            state.advance(layer, slot, local, pass, context)?;
        }
        if draw {
            let counter = self.counter(time);
            let backdrop = backdrop(&counter, &self.text);
            // The captions on regions stand clear of the counter and of
            // one another.
            let kept_clear: Vec<(i64, i64, i64, i64)> = backdrop.into_iter().collect();
            let tops = caption_tops(&self.captions, &kept_clear);
            for (caption, top) in self.captions.iter().zip(tops) {
                let text = &self.storyboard.layers[caption.layer].captions[caption.caption].text;
                self.text.write(
                    &mut self.canvas,
                    text,
                    (caption.place.0, top),
                    film.text_scale,
                    crate::colour::Rgb::WHITE,
                    film.background,
                    caption.amount,
                );
            }
            // The counter stands on black laid half over what is beneath
            // it, as much as it shows.
            if let Some((left, top, right, bottom)) = backdrop {
                let shown = counter.iter().map(|line| line.amount).fold(0.0, f32::max);
                let colour = crate::colour::Rgb::BLACK;
                self.canvas.blend_rectangle((left, top), (right, bottom), colour, BACKDROP * shown);
            }
            for line in &counter {
                // The number in white and the words after it in grey.
                let mut left = line.place.0;
                for (text, colour) in line.count.parts(film.plain) {
                    self.text.write(
                        &mut self.canvas,
                        &text,
                        (left, line.place.1),
                        line.scale,
                        colour,
                        film.background,
                        line.amount,
                    );
                    left += self.text.width(&text, line.scale);
                }
            }
            // A shot that fades out takes the whole frame to black by its
            // end.
            let shots = &self.storyboard.shots;
            let shot = &shots[shots.iter().rposition(|shot| shot.start <= time).unwrap_or(0)];
            if let Some(fade) = shot.fade_out {
                let local = time.since(shot.start);
                let over = shot.length.since(fade.at);
                let faded = progress(local, fade.at, over, fade.easing) as f32;
                let size = self.canvas.size();
                let corner = (i64::from(size.width), i64::from(size.height));
                self.canvas.blend_rectangle((0, 0), corner, crate::colour::Rgb::BLACK, faded);
            }
        }
        Ok(())
    }

    /// The lines of the counter at `time`: the count of every beta-step
    /// the shot in view has shown so far, in its corner, and below it the
    /// bits of the run's term shown then, if one is in view; none in a shot
    /// that hides it, and faded in over a fade at the start of a shot
    /// after one that hid it.
    fn counter(&mut self, time: Seconds) -> Vec<CounterLine> {
        let film = self.storyboard.film;
        let shots = &self.storyboard.shots;
        let shot = shots.iter().rposition(|shot| shot.start <= time).unwrap_or(0);
        let Some(Counter { corner, scale }) = self.storyboard.counter_in(ShotIndex(shot)) else {
            return Vec::new();
        };
        let local = time.since(shots[shot].start);
        let hidden_before = shot
            .checked_sub(1)
            .is_some_and(|before| self.storyboard.counter_in(ShotIndex(before)).is_none());
        let shown_in = if hidden_before {
            progress(local, Seconds::ZERO, film.tempo.short, film.tempo.easing) as f32
        } else {
            1.0
        };
        // A run's page shows the beta-steps its term counts, and the
        // layers that show one run's term count its beta-steps once; the
        // steps of other shots are not counted.
        let in_shot: Vec<usize> = self
            .storyboard
            .layers
            .iter()
            .zip(&self.layers)
            .filter(|(layer, _)| layer.shot.0 == shot)
            .map(|(_, state)| state.slot)
            .collect();
        let shown: Vec<(Option<usize>, u64)> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(index, _)| in_shot.contains(index))
            .filter_map(|(_, slot)| match &slot.reduction {
                Reduction::Page(_) => None,
                Reduction::Run(term) => {
                    Some((Some(std::ptr::from_ref(term.run()).addr()), slot.shown))
                }
                Reduction::Stepped(_) | Reduction::Machine(_) => Some((None, slot.shown)),
            })
            .collect();
        let steps = Count::steps(total_shown(&shown));
        // The run's term most in view, which the count of steps has reached.
        let run = self
            .storyboard
            .layers
            .iter()
            .zip(&self.layers)
            .filter(|(layer, state)| {
                layer.shot.0 == shot
                    && matches!(self.slots[state.slot].reduction, Reduction::Run(_))
            })
            .map(|(layer, state)| {
                let appearance = &layer.appearance;
                let range = (appearance.enter, appearance.leave);
                (state.slot, presence(local, range, appearance.fade, film.tempo.easing))
            })
            .filter(|&(_, seen)| seen > 0.0)
            .max_by(|one, other| one.1.total_cmp(&other.1));
        let bits = run.map(|(slot, seen)| {
            let slot = &mut self.slots[slot];
            (Count::bits(slot.bits_of(slot.shown)), seen * shown_in)
        });
        // The lines set in their columns, the block in the corner.
        let counts: Vec<Count> = std::iter::once(steps.clone())
            .chain(bits.iter().map(|(count, _)| count.clone()))
            .collect();
        let columns = Columns::of(&counts);
        let character = self.text.width("0", scale);
        let across = i64::try_from(columns.across()).unwrap_or(i64::MAX / 2) * character;
        let margin = i64::from(film.size.height) / 30;
        let (frame_width, frame_height) = (i64::from(film.size.width), i64::from(film.size.height));
        let block = counter_left(corner, frame_width, across, margin);
        let left = |count: &Count| {
            block + i64::try_from(columns.start(count)).unwrap_or(i64::MAX / 2) * character
        };
        let (top, bits_top) = counter_tops(corner, frame_height, self.text.height(scale), margin);
        let place = (left(&steps), top);
        let mut lines = vec![CounterLine { count: steps, place, scale, amount: shown_in }];
        if let Some((count, amount)) = bits {
            let place = (left(&count), bits_top);
            lines.push(CounterLine { count, place, scale, amount });
        }
        lines
    }
}

/// The order the layers `layers` are drawn in at `local` in their shot:
/// as the storyboard gives them, but for a card on its way from one place
/// to another, which is drawn after all the rest, over the card that
/// follows it: what moves goes over what stands still.
fn drawing_order(layers: &[Layer], local: Seconds) -> impl Iterator<Item = usize> + '_ {
    let moving = move |layer: &Layer| {
        layer.card.is_some()
            && layer.moves.iter().any(|step| local >= step.at && local < step.at.plus(step.over))
    };
    let standing = layers.iter().enumerate().filter(move |(_, layer)| !moving(layer));
    let moved = layers.iter().enumerate().filter(move |(_, layer)| moving(layer));
    standing.chain(moved).map(|(index, _)| index)
}

/// How much of what is beneath the counter its backdrop darkens: black
/// laid half over it.
const BACKDROP: f32 = 0.5;

/// The rectangle of the backdrop the counter's `lines` stand on, from its
/// top left to its bottom right: the lines', as `text` writes them, and
/// half a character around them; none for no lines.
fn backdrop(lines: &[CounterLine], text: &TextWriter) -> Option<(i64, i64, i64, i64)> {
    let around = text.width("0", lines.first()?.scale) / 2;
    lines
        .iter()
        .map(|line| line.rectangle(text))
        .reduce(|one, other| {
            (one.0.min(other.0), one.1.min(other.1), one.2.max(other.2), one.3.max(other.3))
        })
        .map(|(left, top, right, bottom)| {
            (left - around, top - around, right + around, bottom + around)
        })
}

/// A line of the counter: its count, where it stands from its top left,
/// its scale and how much of it shows.
struct CounterLine {
    count: Count,
    place: (i64, i64),
    scale: u32,
    amount: f32,
}

impl CounterLine {
    /// The rectangle the line covers, from its top left to its bottom
    /// right, as `text` writes it.
    fn rectangle(&self, text: &TextWriter) -> (i64, i64, i64, i64) {
        let (left, top) = self.place;
        let width = text.width(&self.count.text(), self.scale);
        (left, top, left + width, top + text.height(self.scale))
    }
}

/// How much of something that fades in from `enter` over `fade`, and out
/// from `leave` over `fade`, is there at `now`.
/// The beta-steps shown in all, of reductions each shown so far as far as
/// given: those of one run, by the run, counted once, as far as the
/// furthest shows it.
fn total_shown(shown: &[(Option<usize>, u64)]) -> u64 {
    let mut runs: Vec<(usize, u64)> = Vec::new();
    let mut total = 0u64;
    for &(run, steps) in shown {
        match run {
            None => total = total.saturating_add(steps),
            Some(run) => match runs.iter_mut().find(|(known, _)| *known == run) {
                Some((_, furthest)) => *furthest = (*furthest).max(steps),
                None => runs.push((run, steps)),
            },
        }
    }
    runs.iter().fold(total, |total, &(_, steps)| total.saturating_add(steps))
}

fn presence(
    now: Seconds,
    (enter, leave): (Seconds, Option<Seconds>),
    fade: Seconds,
    easing: crate::time::Easing,
) -> f32 {
    let ramp = |from: Seconds| {
        if now < from {
            0.0
        } else if fade.get() <= 0.0 {
            1.0
        } else {
            easing.apply((now.get() - from.get()) / fade.get())
        }
    };
    let leaving = leave.map_or(0.0, ramp);
    (ramp(enter) * (1.0 - leaving)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::ScreenRect;

    #[test]
    fn the_layers_of_one_run_count_its_beta_steps_once() {
        let shown = [(None, 5), (Some(1), 100), (Some(1), 80), (None, 7), (Some(2), 3)];
        assert_eq!(total_shown(&shown), 5 + 100 + 7 + 3);
        assert_eq!(total_shown(&[]), 0);
    }

    /// A card of 12 + 8 in binary, which grows a hundredfold and shrinks
    /// back in a second, far wider than high. Its lines are green, which
    /// no text on the card is.
    fn binary_card() -> Storyboard {
        crate::storyboard::read(
            "film 384x216 30fps\n    background #000000\n    plain #00ff00\n\
             shot a 2.5s\nlayer a/card\n    source exhibit binary-add\n    engine stepper\n    \
             beat 0.2s at 0\n    beat 1.2s at all smooth\n    \
             style move hold 25% tint keep smooth\n    \
             camera at 0s fit whole keep margin 6%\n    \
             title \"binary addition\" at 0s\n",
        )
        .unwrap()
    }

    /// A card of not true on the frame of [`binary_card`], its steps
    /// mixed.
    fn not_true_card() -> Storyboard {
        crate::storyboard::read(
            "film 384x216 30fps\n    background #000000\n    plain #00ff00\n\
             shot a 2.5s\nlayer a/card\n    source exhibit not-true\n    engine stepper\n    \
             beat 0.2s at 0\n    beat 1.2s at all smooth\n    style fade\n    \
             camera at 0s fit whole keep margin 6%\n    \
             title \"Boolean logic\" at 0s\n",
        )
        .unwrap()
    }

    #[test]
    fn a_card_s_display_is_averaged_and_stretched_to_three_and_five_eighths_and_left_as_tiles() {
        // Large enough that the line above the grid, two pixels of the
        // diagram high, is drawn over whole pixels of the frame.
        let board = |contrast: &str| {
            crate::storyboard::read(&format!(
                "film 1152x648 30fps\n    background #000000\n    plain #ffffff\n\
                 shot a 5s\nlayer a/card\n    source exhibit display-draw\n    engine stepper\n    \
                 beat 0.2s at 0\n    beat 1.2s at all smooth\n    \
                 style move hold 25% tint keep smooth\n    \
                 camera at 0s fit whole keep margin 6%\n    \
                 title \"Display\" at 0s\n    average at 1.4s over 0.4s\n    stretch at 2s over 0.5s\n    \
                 result \"#X.X/.X./X.X\" hue 120 at 2.7s land 4s\n{contrast}",
            ))
            .unwrap()
        };
        let storyboard = board("");
        let size = storyboard.film.size;
        let (width, height) = (size.width as usize, size.height as usize);
        let screen = ScreenRect { left: 0.0, top: 0.0, width: width as f64, height: height as f64 };
        let layout = exhibit("display-draw").unwrap().interleaved().unwrap();
        let (cycle, cycles) = (f64::from(layout.cycle_side().0), f64::from(layout.cycles().get()));
        let shape = layout.shape();
        let origin = layout.display_origin();
        let origin = (f64::from(origin.column.get()), f64::from(origin.row.get()));
        let dimensions = layout.dimensions();
        let dimensions = (dimensions.width.get(), dimensions.height.get());
        // The middle of the first block of each pixel of the display, its
        // green read at a frame, and whether the drawing lit it; the green
        // of the first block below the grid; and the greens just above the
        // grid's first block and just right of its last.
        let read = |director: &mut Director, frame: u32| {
            director.seek(FrameIndex::new(frame)).unwrap();
            let bytes = director.draw(FrameIndex::new(frame)).unwrap().to_vec();
            let view = director.layers[0].view.unwrap();
            let (across, down) = view.scales(screen);
            let green = |(x, y): (f64, f64)| {
                let (x, y) = ((x - view.left) * across, (y - view.top) * down);
                bytes[(y as usize * width + x as usize) * 3 + 1]
            };
            let pixels: Vec<(u8, bool)> = (0..shape.rows)
                .flat_map(|row| (0..shape.columns).map(move |column| (column, row)))
                .map(|(column, row)| {
                    let x = origin.0 + (f64::from(column) * cycles + 0.5) * cycle;
                    let y = origin.1 + (f64::from(row) * cycles + 0.5) * cycle;
                    (green((x, y)), column == row || column + row == 2)
                })
                .collect();
            assert_eq!(pixels.len(), 9);
            let (columns, rows) = (f64::from(shape.columns), f64::from(shape.rows));
            let below = green((origin.0 + 0.5 * cycle, origin.1 + rows * cycles * cycle + 4.0));
            // The brightest pixel of the frame above the grid, over its
            // columns, and of the diagram right of it, a pixel of the
            // frame clear of the grid, up to a little past the diagram.
            let (grid_right, edge) = (origin.0 + columns * cycles * cycle, 1.0 / across);
            let (diagram_right, diagram_bottom) =
                (f64::from(dimensions.0), f64::from(dimensions.1));
            let (mut above, mut right) = (0, 0);
            for row in 0..height {
                for column in 0..width {
                    let x = view.left + column as f64 / across;
                    let y = view.top + row as f64 / down;
                    let value = bytes[(row * width + column) * 3 + 1];
                    let past = 4.0 * edge;
                    if x > origin.0 + edge
                        && x < grid_right - edge
                        && y > -past
                        && y < origin.1 - edge
                    {
                        above = above.max(value);
                    }
                    if x > grid_right + edge
                        && x < diagram_right + past
                        && y > -past
                        && y < diagram_bottom + past
                    {
                        right = right.max(value);
                    }
                }
            }
            (pixels, below, (above, right))
        };
        let near = |value: u8, share: f64| (f64::from(value) - share * 255.0).abs() <= 2.0;
        let mut director = Director::new(storyboard).unwrap();
        // Before it is averaged, the line of its binder runs above the
        // grid, and more of the diagram right of it.
        let (_, _, (above, right)) = read(&mut director, 40);
        assert!(above > 0 && right > 0, "{above} {right}");
        // Averaged, each block as bright as the share of it its lines
        // light, a lit pixel's a little more than an unlit one's; and
        // nothing above the grid or right of it, not even the binder's line
        // averaged.
        let (pixels, below, beside) = read(&mut director, 57);
        for (value, lit) in pixels {
            let density = layout.block_density(lit);
            let share = density.lit as f64 / density.area as f64;
            assert!(near(value, share), "averaged: {value}, {share}");
        }
        assert!(below > 0, "below the grid: {below}");
        assert_eq!(beside, (0, 0));
        // Stretched, at the display's calibration, the part below the grid
        // in proportion.
        let (pixels, below, beside) = read(&mut director, 78);
        for (value, lit) in pixels {
            assert!(near(value, if lit { 0.625 } else { 0.375 }), "stretched: {value}, {lit}");
        }
        assert!(below > 0, "below the grid: {below}");
        assert_eq!(beside, (0, 0));
        // Turned to the result's green, the grid alone, as tiles: nothing
        // around it.
        let (pixels, below, beside) = read(&mut director, 119);
        for (value, lit) in pixels {
            assert!(near(value, if lit { 0.625 } else { 0.375 }), "turned: {value}, {lit}");
        }
        assert_eq!((below, beside), (0, (0, 0)));
        // Risen to full contrast once stretched: an unlit pixel black and a
        // lit one at full, white and then green.
        let mut director = Director::new(board("    contrast at 2.5s over 0.1s\n")).unwrap();
        for frame in [78, 119] {
            for (value, lit) in read(&mut director, frame).0 {
                assert!(near(value, if lit { 1.0 } else { 0.0 }), "{frame}: {value}, {lit}");
            }
        }
    }

    #[test]
    fn on_every_frame_a_card_s_term_fills_its_room_one_way_at_one_scale_in_its_middle() {
        // 12 + 8 in binary, far wider than high, stretched down; and not
        // true, which keeps its proportions.
        let stretched = card_fills_its_room(binary_card());
        assert!(stretched > 10, "{stretched} frames stretched");
        assert_eq!(card_fills_its_room(not_true_card()), 0);
    }

    /// Checks that on every frame of `storyboard`'s card, its term is in
    /// the middle of its room, as large as fits at one scale across and
    /// down, but stretched across to an eighth of the room's width and
    /// down to a quarter of its height where it would fill less; and how
    /// many frames it is stretched on.
    fn card_fills_its_room(storyboard: Storyboard) -> usize {
        let layer = &storyboard.layers[0];
        let card = layer.card.as_ref().unwrap();
        let size = storyboard.film.size;
        let (width, height) = (size.width as usize, size.height as usize);
        let mut director = Director::new(storyboard.clone()).unwrap();
        let widest = director.layers[0].widest;
        let layout = card::Layout::new(card, (width as f64, height as f64), widest);
        // The room: the free part of the card less half the camera's
        // margin; and its middle.
        let free = (height as f64 - layout.top - layout.bottom, width as f64);
        let room = (0.94 * free.0, 0.94 * free.1);
        let (rows, columns) = (
            (layout.top + 0.03 * free.0, layout.top + 0.97 * free.0),
            (0.03 * free.1, 0.97 * free.1),
        );
        let middle = ((rows.0 + rows.1) / 2.0, (columns.0 + columns.1) / 2.0);
        let screen = ScreenRect { left: 0.0, top: 0.0, width: width as f64, height: height as f64 };
        let mut stretched = 0;
        for frame in 0..director.frames() {
            let bytes = director.draw(FrameIndex::new(frame)).unwrap();
            let (mut seen_rows, mut seen_columns) = ((usize::MAX, 0), (usize::MAX, 0));
            for row in 0..height {
                for column in 0..width {
                    let pixel = &bytes[(row * width + column) * 3..][..3];
                    if pixel[1] > 0 && pixel[0] == 0 {
                        seen_rows = (seen_rows.0.min(row), seen_rows.1.max(row));
                        seen_columns = (seen_columns.0.min(column), seen_columns.1.max(column));
                    }
                }
            }
            assert!(seen_rows.0 <= seen_rows.1, "frame {frame}: no term");
            // Inside the room, a pixel and a half for the edges of lines,
            // which a line in motion between pixels spreads over two.
            let (top, bottom) = (seen_rows.0 as f64, seen_rows.1 as f64 + 1.0);
            let (left, right) = (seen_columns.0 as f64, seen_columns.1 as f64 + 1.0);
            assert!(
                top >= rows.0 - 1.5 && bottom <= rows.1 + 1.5,
                "frame {frame}: rows {top} to {bottom}, the room {rows:?}"
            );
            assert!(
                left >= columns.0 - 1.5 && right <= columns.1 + 1.5,
                "frame {frame}: columns {left} to {right}, the room {columns:?}"
            );
            // Its middle on the room's, within two pixels for the faint
            // ends of lines fading in or out.
            let seen = ((top + bottom) / 2.0, (left + right) / 2.0);
            assert!(
                (seen.0 - middle.0).abs() <= 2.0 && (seen.1 - middle.1).abs() <= 2.0,
                "frame {frame}: the middle at {seen:?}, the room's at {middle:?}"
            );
            // As large as fits: the room filled across or down, within
            // three pixels for the faint ends of lines, unless a pixel of
            // the picture is as large as it may be.
            let (across, down) = director.layers[0].view.unwrap().scales(screen);
            let largest = height as f64 / 24.0;
            if across.max(down) < largest * (1.0 - 1e-9) {
                let short = (room.0 - (bottom - top)).min(room.1 - (right - left));
                assert!(short <= 3.0, "frame {frame}: {short} pixels short of the room");
                // At one scale, unless it would fill less than an eighth of
                // the room's width or a quarter of its height: then
                // stretched that way to fill that much, and no more.
                let (high, wide) = (room.0 / 4.0, room.1 / 8.0);
                assert!(bottom - top >= high - 3.0, "frame {frame}: {} high", bottom - top);
                assert!(right - left >= wide - 3.0, "frame {frame}: {} wide", right - left);
            }
            let (high, wide) = (room.0 / 4.0, room.1 / 8.0);
            if across > down * (1.0 + 1e-9) {
                assert!((right - left - wide).abs() <= 3.0, "frame {frame}: stretched across");
                stretched += 1;
            } else if down > across * (1.0 + 1e-9) {
                assert!((bottom - top - high).abs() <= 3.0, "frame {frame}: stretched down");
                stretched += 1;
            }
        }
        stretched
    }

    #[test]
    fn no_state_of_a_wide_card_is_so_small_that_its_largest_pixel_holds_it_back() {
        let storyboard = binary_card();
        let card = storyboard.layers[0].card.as_ref().unwrap();
        let size = storyboard.film.size;
        let (width, height) = (f64::from(size.width), f64::from(size.height));
        let mut director = Director::new(storyboard.clone()).unwrap();
        let layout = card::Layout::new(card, (width, height), director.layers[0].widest);
        let room = (0.94 * (height - layout.top - layout.bottom), 0.94 * width);
        let slot = &mut director.slots[0];
        let total = slot.reduction.total().unwrap();
        for state in 0..=total {
            let term = slot.reduction.state(state);
            let extent = director.layouter.extent(slot.reduction.store(), term);
            let largest = height / 24.0;
            let filled = (extent.width as f64 * largest / room.1)
                .max(extent.height as f64 * largest / room.0);
            assert!(filled >= 1.0, "state {state}: {filled}");
        }
    }

    #[test]
    fn a_card_drawn_cold_at_a_late_frame_is_drawn_as_when_every_frame_before_it_was() {
        let storyboard = binary_card();
        let mut stepped = Director::new(storyboard.clone()).unwrap();
        let frames: Vec<Vec<u8>> = (0..stepped.frames())
            .map(|frame| stepped.draw(FrameIndex::new(frame)).unwrap().to_vec())
            .collect();
        let last = stepped.frames() - 1;
        for late in [last / 3, last / 2, last] {
            let mut cold = Director::new(storyboard.clone()).unwrap();
            for frame in 0..late {
                cold.skip(FrameIndex::new(frame)).unwrap();
            }
            // Its layer and its reduction as new, as if the film started
            // at this frame.
            let fresh = Director::new(storyboard.clone()).unwrap();
            cold.layers = fresh.layers;
            cold.slots = fresh.slots;
            let drawn = cold.draw(FrameIndex::new(late)).unwrap();
            assert!(drawn == frames[late as usize].as_slice(), "frame {late}");
        }
    }

    /// A card of Church addition, its term risen from the words of its
    /// example, reduced, held, wound back in a few frames and reduced
    /// again.
    const CARD: &str = "film 192x108 30fps\n    background #000000\n    plain #8a8aa0\n\
        palette\n    variable 0  argument 220  link 55\n    value 215  operation 0  result 120\n\
        shot cards 6s\nlayer cards/add\n    source  exhibit church-add\n    engine  stepper\n    \
        beat 1.50s at 0\n    beat 3.00s at all\n    beat 3.10s at all\n    \
        beat 3.20s at 0 linear\n    beat 5.80s at all linear\n    \
        style move hold 16.667% tint mix smoother\n    mark variable redex\n    \
        mark argument argument\n    mark link link\n    \
        camera at 0s fit whole squeeze 40x margin 6%\n    follow 0.25s\n    \
        title \"Church numerals\" at 0s\n    \
        example at 0.10s spread 0.30s rise 0.50s gather 0.80s white 1.10s\n    \
        say \"3\" argument 1 hue value\n    say \"+\" function hue operation\n    \
        say \"5\" argument 2 hue value\n    result \"8\" hue result at 3.00s land 3.20s\n";

    #[test]
    fn a_card_s_colours_carried_by_counting_draw_what_walking_each_step_draws() {
        let storyboard = crate::storyboard::read(CARD).unwrap();
        let mut counting = Director::new(storyboard.clone()).unwrap();
        let mut walking = Director::new(storyboard).unwrap();
        for slot in &mut walking.slots {
            slot.motions.walks_alike = true;
        }
        for frame in 0..counting.frames() {
            let index = FrameIndex::new(frame);
            let counted = counting.draw(index).unwrap().to_vec();
            assert!(walking.draw(index).unwrap() == counted.as_slice(), "frame {frame}");
        }
        // The card's colours start all alike, which is what lets them be
        // carried by counting: were they to start otherwise, every step
        // would be walked again, and drawing a card would slow down.
        assert!(counting.layers.iter().all(|layer| layer.carries_alike() == Some(true)));
    }

    /// The card above with a counter, and a shot after it whose term goes
    /// a step at a time.
    fn two_shots() -> Storyboard {
        let text = CARD.replace("plain #8a8aa0\n", "plain #8a8aa0\n    counter bottom-right\n")
            + "shot after 2s\nlayer after/add\n    \
               source term \"church_add (λf x. f (f x)) (λf x. f x)\"\n    \
               engine stepper normal-order\n    steps each 0.3s\n    \
               style move hold 25% tint mix smoother\n    mark variable redex\n    \
               camera at 0s fit whole keep margin 10%\n    follow 0.4s\n";
        crate::storyboard::read(&text).unwrap()
    }

    /// A few frames from `first` on, drawn by `director`.
    fn drawn(director: &mut Director, first: u32) -> Vec<Vec<u8>> {
        (first..first + 4)
            .map(|frame| director.draw(FrameIndex::new(frame)).unwrap().to_vec())
            .collect()
    }

    #[test]
    fn the_counter_counts_its_own_shot_s_steps_and_fades_in_after_a_shot_that_hid_it() {
        let storyboard = two_shots();
        let rate = storyboard.film.rate;
        let second = rate.frames_in(storyboard.shots[1].start);
        let counted = |director: &mut Director, frame: u32| {
            let frame = FrameIndex::new(frame);
            director.draw(frame).unwrap();
            let lines = director.counter(rate.time(frame));
            lines.into_iter().map(|line| (line.count, line.amount)).collect::<Vec<_>>()
        };
        // The card's steps are counted in its shot, and not in the next.
        let mut director = Director::new(storyboard.clone()).unwrap();
        director.seek(FrameIndex::new(second - 1)).unwrap();
        let before = counted(&mut director, second - 1);
        assert!(before.len() == 1 && before[0].0 != Count::steps(0) && before[0].1 == 1.0);
        assert_eq!(counted(&mut director, second), [(Count::steps(0), 1.0)]);
        // A shot that hides it shows none, and the next fades it in.
        let mut hidden = storyboard;
        hidden.shots[0].counter = crate::storyboard::ShotCounter::Off;
        let mut director = Director::new(hidden.clone()).unwrap();
        director.seek(FrameIndex::new(second - 1)).unwrap();
        assert_eq!(counted(&mut director, second - 1), []);
        let fade = rate.frames_in(hidden.film.tempo.short);
        let amounts: Vec<f32> =
            (second..=second + fade).map(|frame| counted(&mut director, frame)[0].1).collect();
        assert_eq!(amounts[0], 0.0);
        assert!(amounts.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(amounts[amounts.len() - 1], 1.0);
    }

    #[test]
    fn a_film_made_larger_draws_its_counter_as_the_same_pixel_art_in_larger_pixels() {
        use crate::storyboard::{EnlargeOptions, FrameSize};
        // A frame whose height is thirty times a whole number either way,
        // so that the counter's margin is too, and a counter small enough
        // to stand in its corner beside the term, not over it.
        let mut storyboard = two_shots();
        storyboard.film.size = FrameSize { width: 320, height: 240 };
        let counter = storyboard.film.counter.expect("counted");
        storyboard.film.counter = Some(Counter { scale: 1, ..counter });
        let factor = std::num::NonZeroU32::new(2).unwrap();
        let larger = storyboard.clone().enlarged(EnlargeOptions { factor }).unwrap();
        let rate = storyboard.film.rate;
        let frame = FrameIndex::new(rate.frames_in(storyboard.shots[1].start) + 3);
        let draw = |storyboard: Storyboard| {
            let mut director = Director::new(storyboard).unwrap();
            director.seek(frame).unwrap();
            let bytes = director.draw(frame).unwrap().to_vec();
            (bytes, director)
        };
        let ((small, mut director), (large, _)) = (draw(storyboard), draw(larger));
        let lines = director.counter(rate.time(frame));
        let (left, top, right, bottom) = backdrop(&lines, &director.text).unwrap();
        // Wherever the counter stands, on black over nothing, each pixel of
        // the larger frame is the pixel of the frame at its own size that
        // it is part of: its text the same pixel art in larger pixels.
        let pixel = |bytes: &[u8], width: i64, (column, row): (i64, i64)| {
            let index = usize::try_from((row * width + column) * 3).unwrap();
            [bytes[index], bytes[index + 1], bytes[index + 2]]
        };
        let mut shades = std::collections::BTreeSet::new();
        for row in 2 * top..2 * bottom {
            for column in 2 * left..2 * right {
                let own = pixel(&small, 320, (column / 2, row / 2));
                assert_eq!(pixel(&large, 640, (column, row)), own, "{column},{row}");
                shades.insert(own);
            }
        }
        // And it is text: black, the plain colour and white at least.
        assert!(shades.len() >= 3, "{shades:?}");
    }

    #[test]
    fn the_counter_stands_on_black_laid_half_over_what_is_beneath_it() {
        let mut storyboard = two_shots();
        storyboard.film.background = crate::colour::Rgb::WHITE;
        let mut hidden = storyboard.clone();
        hidden.film.counter = None;
        let (rate, size) = (storyboard.film.rate, storyboard.film.size);
        let frame = FrameIndex::new(rate.frames_in(storyboard.shots[1].start) + 3);
        let draw = |storyboard: Storyboard| {
            let mut director = Director::new(storyboard).unwrap();
            director.seek(frame).unwrap();
            let bytes = director.draw(frame).unwrap().to_vec();
            (bytes, director)
        };
        let (bytes, mut director) = draw(storyboard);
        let (beneath, _) = draw(hidden);
        let lines = director.counter(rate.time(frame));
        let (left, top, right, bottom) = backdrop(&lines, &director.text).unwrap();
        // Half a character around the line.
        let around = director.text.width("0", lines[0].scale) / 2;
        let (line_left, line_top, line_right, line_bottom) = lines[0].rectangle(&director.text);
        assert_eq!(
            (left, top, right, bottom),
            (line_left - around, line_top - around, line_right + around, line_bottom + around)
        );
        // Around the line and its shadow, what is beneath it half black
        // within the backdrop, and as it is outside it.
        let shadow = i64::from(lines[0].scale);
        let (mut darkened, mut kept) = (0, 0);
        for row in 0..i64::from(size.height) {
            for column in 0..i64::from(size.width) {
                let index =
                    usize::try_from((row * i64::from(size.width) + column) * 3 + 1).unwrap();
                let (with, without) = (bytes[index], beneath[index]);
                let inside = (left..right).contains(&column) && (top..bottom).contains(&row);
                let on_line = (line_left..line_right + shadow).contains(&column)
                    && (line_top..line_bottom + shadow).contains(&row);
                if !inside {
                    assert_eq!(with, without, "{column},{row}");
                    kept += 1;
                } else if !on_line {
                    assert!(with.abs_diff(without / 2) <= 1, "{column},{row}: {with} {without}");
                    darkened += 1;
                }
            }
        }
        assert!(darkened > 0 && kept > 0);
        // No lines, no backdrop.
        assert_eq!(backdrop(&[], &director.text), None);
    }

    #[test]
    fn a_card_on_its_way_into_the_grid_is_drawn_whole_over_the_card_that_follows_it() {
        let first = "film 384x216 30fps\n    background #000000\n    plain #ffffff\n\
             shot a 4s\nlayer a/first\n    source exhibit not-true\n    engine stepper\n    \
             beat 0.2s at 0\n    beat 1s at all smooth\n    style fade\n    \
             place cell 1,1 of 1x2\n    camera at 0s fit whole keep margin 6%\n    \
             title \"first\" at 0s\n    move at 2s over 1.2s to cell 1,3 of 4x4\n";
        let second = "layer a/second\n    source exhibit not-true\n    engine stepper\n    \
             beat 3s at 0\n    style fade\n    place cell 1,1 of 1x2\n    \
             camera at 0s fit whole keep margin 6%\n    title \"second\" at 2s\n    \
             appear at 2s fade 0.3s\n";
        let both = crate::storyboard::read(&format!("{first}{second}")).unwrap();
        let alone = crate::storyboard::read(first).unwrap();
        let frame = FrameIndex::new(78);
        let draw = |storyboard: &Storyboard| {
            let mut director = Director::new(storyboard.clone()).unwrap();
            director.seek(frame).unwrap();
            director.draw(frame).unwrap().to_vec()
        };
        let (with, without) = (draw(&both), draw(&alone));
        // Half way into the grid, over the second card's box.
        let local = both.film.rate.time(frame);
        let moving = LayerState::rectangle(&both.layers[0], &both, local);
        let still = LayerState::rectangle(&both.layers[1], &both, local);
        assert!(moving.top < still.top + still.height && moving.left < still.left + still.width);
        let width = both.film.size.width as usize;
        let inside = |(column, row): (usize, usize)| {
            let (x, y) = (column as f64, row as f64);
            x >= moving.left + 3.0
                && x < moving.left + moving.width - 3.0
                && y >= moving.top + 3.0
                && y < moving.top + moving.height - 3.0
        };
        let (mut covered, mut beside) = (0, 0);
        for row in 0..both.film.size.height as usize {
            for column in 0..width {
                let at = (row * width + column) * 3;
                if inside((column, row)) {
                    assert_eq!(with[at..at + 3], without[at..at + 3], "{column},{row}");
                    covered += 1;
                } else if with[at..at + 3] != without[at..at + 3] {
                    beside += 1;
                }
            }
        }
        // The second card shows beside it.
        assert!(covered > 0 && beside > 0, "{covered} {beside}");
    }

    #[test]
    fn a_shot_that_fades_out_is_black_on_its_last_frame_and_untouched_before_its_fade() {
        let plain = two_shots();
        let mut fading = plain.clone();
        let at = Seconds::new(1.0).unwrap();
        fading.shots[1].fade_out =
            Some(crate::storyboard::FadeOut { at, easing: crate::time::Easing::Smoother });
        let rate = plain.film.rate;
        let start = rate.frames_in(plain.shots[1].start);
        let frames = Director::new(plain.clone()).unwrap().frames();
        let draw = |storyboard: &Storyboard, frame: u32| {
            let mut director = Director::new(storyboard.clone()).unwrap();
            director.seek(FrameIndex::new(frame)).unwrap();
            director.draw(FrameIndex::new(frame)).unwrap().to_vec()
        };
        let light = |bytes: &[u8]| bytes.iter().map(|&byte| u64::from(byte)).sum::<u64>();
        // Before its fade, as it would be; half way, darker; on its last
        // frame, black.
        let before = start + rate.frames_in(at) - 2;
        assert_eq!(draw(&fading, before), draw(&plain, before));
        let half = start + rate.frames_in(Seconds::new(1.5).unwrap());
        let (faded, unfaded) = (light(&draw(&fading, half)), light(&draw(&plain, half)));
        assert!(0 < faded && faded < unfaded, "{faded} of {unfaded}");
        assert!(draw(&fading, frames - 1).iter().all(|&byte| byte <= 1));
    }

    #[test]
    fn a_seek_draws_what_going_through_every_frame_draws() {
        let storyboard = two_shots();
        assert_eq!(Director::new(storyboard.clone()).unwrap().frames(), 240);
        // In the card's motion, in its rewind, and in the shot after it.
        for first in [50, 94, 190] {
            let mut skipping = Director::new(storyboard.clone()).unwrap();
            for frame in 0..first {
                skipping.skip(FrameIndex::new(frame)).unwrap();
            }
            let mut seeking = Director::new(storyboard.clone()).unwrap();
            seeking.seek(FrameIndex::new(first)).unwrap();
            assert!(drawn(&mut seeking, first) == drawn(&mut skipping, first), "frame {first}");
        }
    }

    #[test]
    fn the_terms_of_the_parts_rise_over_their_words_and_no_band_hides_them() {
        let storyboard = crate::storyboard::read(
            "film 384x216 30fps\n    background #000000\n    plain #ffffff\n    \
             tempo smooth 0.2s 0.6s\n\
             shot a 4s\nlayer a/card\n    source exhibit not-true\n    engine stepper\n    \
             beat 3.5s at 0\n    style move hold 25% tint keep smooth\n    \
             camera at 0s fit whole keep margin 6%\n    title \"truth values\" at 0s\n    \
             example at 0s spread 0.3s rise 1s gather 2s white 3s\n    \
             say \"not\" function #ff0000\n    say \"true\" argument 1 #0000ff\n",
        )
        .unwrap();
        let (width, height) = (384, 216);
        let mut director = Director::new(storyboard).unwrap();
        let frames: Vec<Vec<u8>> =
            (0..=36).map(|frame| director.draw(FrameIndex::new(frame)).unwrap().to_vec()).collect();
        let lit = |frame: &[u8], column: usize, row: usize| {
            frame[(row * width + column) * 3..][..3].iter().any(|&channel| channel > 8)
        };
        // Just before the terms rise, the words stand apart along the
        // bottom, and nothing else is in the lower half.
        let before = &frames[29];
        let rows: Vec<usize> = (height / 2..height)
            .filter(|&row| (0..width).any(|column| lit(before, column, row)))
            .collect();
        assert!(!rows.is_empty());
        // A fifth of the way up, each term still over its words, its lines
        // show among them, where only black was.
        let rising = &frames[36];
        let shown = rows
            .iter()
            .flat_map(|&row| (0..width).map(move |column| (column, row)))
            .filter(|&(column, row)| lit(rising, column, row) && !lit(before, column, row))
            .count();
        assert!(shown > 20, "{shown} pixels of the terms among the words");
    }

    #[test]
    fn presence_fades_in_and_out() {
        use crate::time::Easing;
        let second = |value| Seconds::new(value).unwrap();
        assert_eq!(presence(second(0.5), (second(1.0), None), second(1.0), Easing::Smooth), 0.0);
        assert_eq!(presence(second(1.5), (second(1.0), None), second(1.0), Easing::Smooth), 0.5);
        assert_eq!(
            presence(second(3.0), (second(1.0), Some(second(2.5))), second(1.0), Easing::Smooth),
            0.5
        );
        assert_eq!(presence(second(1.0), (second(1.0), None), Seconds::ZERO, Easing::Smooth), 1.0);
    }
}
