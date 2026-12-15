//! The director: frame by frame, every layer's reduction taken as far as
//! its schedule says, its camera moved, its picture drawn, the overlays
//! written, and the frame handed out in sRGB.

mod card;
mod framed;
mod layer;
mod moving;
mod notation;

use std::fmt;
use std::rc::Rc;

use lambda_diagram::{Layouter, PixelLimit, Style};
use lambda_library::StandardLibrary;
use lambda_term::{TermId, TermStore};

use self::layer::{LayerState, Slot};
use crate::colour::SrgbTable;
use crate::motion::TreeLimit;
use crate::raster::{Accumulator, Canvas, TextWriter};
use crate::schedule::ScheduleError;
use crate::source::exhibit::exhibit;
use crate::source::{
    MachineSourceOptions, MachineTerm, RecordedRun, Reduction, RunPage, RunTerm, RunTermOptions,
    SourceError, StepLimit, SteppedTerm, read_term,
};
use crate::storyboard::{
    CopyTint, Corner, Engine, LayerIndex, MarkRule, RunIndex, RunView, SourceSpec, StepStyle,
    Storyboard,
};
use crate::time::{FrameIndex, Seconds};

/// The most pixels a picture drawn whole may have: two bytes a pixel are
/// held while it is labelled.
pub const PICTURE_LIMIT: PixelLimit = PixelLimit::pixels(1 << 25);

/// The most positions a state of a card's reduction may have to be shown
/// in motion, its colours carried.
const CARD_TREE_LIMIT: TreeLimit = TreeLimit::positions(1 << 22);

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

/// Makes the frames of a storyboard, one after another.
pub struct Director {
    storyboard: Storyboard,
    slots: Vec<Slot>,
    layers: Vec<LayerState>,
    canvas: Canvas,
    accumulator: Accumulator,
    layouter: Layouter,
    text: TextWriter,
    srgb: SrgbTable,
    bytes: Vec<u8>,
    next: FrameIndex,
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
            // The definitions bound around the term.
            let mut bindings = 0;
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
                    let linked = exhibit.linked(components, library);
                    bindings = linked.bindings;
                    Some(reduction(library.store().clone(), linked.term, *engine).map_err(failed)?)
                }
                SourceSpec::Same(_) => None,
                SourceSpec::Run { run: RunIndex(run), view } => {
                    let recorded = match &runs[*run] {
                        Some(recorded) => Rc::clone(recorded),
                        None => {
                            let recorded =
                                Rc::new(RecordedRun::new(&storyboard.runs[*run]).map_err(failed)?);
                            runs[*run] = Some(Rc::clone(&recorded));
                            recorded
                        }
                    };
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
                    slots.push(Slot::new(reduction, bindings, limit));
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
        let size = storyboard.film.size;
        Ok(Self {
            storyboard,
            slots,
            layers,
            canvas: Canvas::new(size),
            accumulator: Accumulator::new(size.width, size.height),
            layouter: Layouter::new(Style::Standard),
            text: TextWriter::unscii_8(),
            srgb: SrgbTable::new(),
            bytes: Vec::new(),
            next: FrameIndex::FIRST,
        })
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
        self.advance(frame, false)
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
        self.advance(frame, true)?;
        self.canvas.encode(&self.srgb, &mut self.bytes);
        Ok(&self.bytes)
    }

    fn advance(&mut self, frame: FrameIndex, draw: bool) -> Result<(), FilmError> {
        assert_eq!(frame, self.next, "frames are made in order");
        self.next = frame.next();
        let film = self.storyboard.film;
        let time = film.rate.time(frame);
        let shot = self.storyboard.shots.iter().rposition(|shot| shot.start <= time).unwrap_or(0);
        if draw {
            self.canvas.fill(film.background);
        }
        for index in 0..self.layers.len() {
            let layer = &self.storyboard.layers[index];
            if layer.shot.0 != shot {
                continue;
            }
            let start = self.storyboard.shots[shot].start;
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
            };
            // A layer not in view is gone through, not drawn.
            let appearance = &layer.appearance;
            let seen = presence(local, appearance.enter, appearance.leave, appearance.fade) > 0.0;
            state.advance(layer, slot, local, draw && seen, context)?;
        }
        if draw {
            self.write_counter();
        }
        Ok(())
    }

    /// The count of every beta-step shown so far, in its corner.
    fn write_counter(&mut self) {
        let film = self.storyboard.film;
        let Some(corner) = film.counter else { return };
        // A run's page shows the beta-steps its term counts, and the
        // layers that show one run's term count its beta-steps once.
        let shown: Vec<(Option<usize>, u64)> = self
            .slots
            .iter()
            .filter_map(|slot| match &slot.reduction {
                Reduction::Page(_) => None,
                Reduction::Run(term) => {
                    Some((Some(std::ptr::from_ref(term.run()).addr()), slot.shown))
                }
                Reduction::Stepped(_) | Reduction::Machine(_) => Some((None, slot.shown)),
            })
            .collect();
        let total = total_shown(&shown);
        let text = format!("β {}", grouped(total));
        let scale = film.text_scale;
        let width = self.text.width(&text, scale);
        let height = self.text.height(scale);
        let margin = i64::from(film.size.height) / 30;
        let (frame_width, frame_height) = (i64::from(film.size.width), i64::from(film.size.height));
        let left = match corner {
            Corner::TopLeft | Corner::BottomLeft => margin,
            Corner::TopRight | Corner::BottomRight => frame_width - margin - width,
        };
        let top = match corner {
            Corner::TopLeft | Corner::TopRight => margin,
            Corner::BottomLeft | Corner::BottomRight => frame_height - margin - height,
        };
        self.text.write(
            &mut self.canvas,
            &text,
            (left, top),
            scale,
            film.plain,
            film.background,
            1.0,
        );
    }
}

/// `number` with its digits in groups of three.
#[must_use]
pub fn grouped(number: u64) -> String {
    let digits = number.to_string();
    let mut text = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            text.push(',');
        }
        text.push(digit);
    }
    text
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

fn presence(now: Seconds, enter: Seconds, leave: Option<Seconds>, fade: Seconds) -> f32 {
    let ramp = |from: Seconds| {
        if now < from {
            0.0
        } else if fade.get() <= 0.0 {
            1.0
        } else {
            ((now.get() - from.get()) / fade.get()).min(1.0)
        }
    };
    let leaving = leave.map_or(0.0, ramp);
    (ramp(enter) * (1.0 - leaving)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_grouped_in_threes() {
        assert_eq!(grouped(0), "0");
        assert_eq!(grouped(999), "999");
        assert_eq!(grouped(1000), "1,000");
        assert_eq!(grouped(50_628_811), "50,628,811");
    }

    #[test]
    fn the_layers_of_one_run_count_its_beta_steps_once() {
        let shown = [(None, 5), (Some(1), 100), (Some(1), 80), (None, 7), (Some(2), 3)];
        assert_eq!(total_shown(&shown), 5 + 100 + 7 + 3);
        assert_eq!(total_shown(&[]), 0);
    }

    #[test]
    fn no_frame_of_a_card_shows_its_term_outside_the_card_s_room() {
        // 12 + 8 in binary grows from a few hundred positions to tens of
        // thousands in a second: faster than its camera eases after it.
        // Its lines are green, which no text on the card is. A term cut at
        // the card's edge crosses the strip between the room and the edge.
        let storyboard = crate::storyboard::read(
            "film 384x216 30fps\n    background #000000\n    plain #00ff00\n\
             shot a 2.5s\nlayer a/card\n    source exhibit binary-add\n    engine stepper\n    \
             beat 0.2s at 0\n    beat 1.2s at all linear\n    \
             style move hold 0.1s tint keep smooth\n    \
             camera at 0s fit whole keep margin 6%\n    follow 0.4s\n    \
             title \"binary addition\" at 0s\n",
        )
        .unwrap();
        let layer = &storyboard.layers[0];
        let card = layer.card.as_ref().unwrap();
        let size = storyboard.film.size;
        let (width, height) = (size.width as usize, size.height as usize);
        let layout = card::Layout::new(card, (width as f64, height as f64), None);
        // The free part of the card less half the camera's margin, and a
        // pixel for the edges of lines.
        let free = (height as f64 - layout.top - layout.bottom, width as f64);
        let rows = (layout.top + 0.03 * free.0 - 1.0, layout.top + 0.97 * free.0 + 1.0);
        let columns = (0.03 * free.1 - 1.0, 0.97 * free.1 + 1.0);
        let mut director = Director::new(storyboard.clone()).unwrap();
        for frame in 0..director.frames() {
            let bytes = director.draw(FrameIndex::new(frame)).unwrap();
            let mut seen = 0;
            for row in 0..height {
                for column in 0..width {
                    let pixel = &bytes[(row * width + column) * 3..][..3];
                    if pixel[1] > 40 && pixel[1] > pixel[0].saturating_add(30) {
                        let (row, column) = (row as f64, column as f64);
                        let within = (rows.0..rows.1).contains(&row)
                            && (columns.0..columns.1).contains(&column);
                        assert!(within, "frame {frame}: the term at row {row}, column {column}");
                        seen += 1;
                    }
                }
            }
            assert!(seen > 0, "frame {frame}: no term");
        }
    }

    #[test]
    fn on_every_frame_a_card_s_term_fills_half_its_room_or_more() {
        // 12 + 8 in binary grows a hundredfold and shrinks back in a
        // second, far wider than high: the camera looks ahead as it grows,
        // cuts in as it shrinks, and squeezes it to fill half the room's
        // height at least. Its lines are green, which no text on the card
        // is.
        let storyboard = crate::storyboard::read(
            "film 384x216 30fps\n    background #000000\n    plain #00ff00\n\
             shot a 2.5s\nlayer a/card\n    source exhibit binary-add\n    engine stepper\n    \
             beat 0.2s at 0\n    beat 1.2s at all ease-in-out\n    \
             style move hold 0.1s tint keep smooth\n    \
             camera at 0s fit whole squeeze 40x margin 6%\n    follow 0.25s\n    \
             title \"binary addition\" at 0s\n",
        )
        .unwrap();
        let layer = &storyboard.layers[0];
        let card = layer.card.as_ref().unwrap();
        let size = storyboard.film.size;
        let (width, height) = (size.width as usize, size.height as usize);
        let layout = card::Layout::new(card, (width as f64, height as f64), None);
        // The room: the free part of the card less half the camera's margin.
        let free = (height as f64 - layout.top - layout.bottom, width as f64);
        let room = (0.94 * free.0, 0.94 * free.1);
        let mut director = Director::new(storyboard.clone()).unwrap();
        let mut least = f64::INFINITY;
        for frame in 0..director.frames() {
            let bytes = director.draw(FrameIndex::new(frame)).unwrap();
            let (mut rows, mut columns) = ((usize::MAX, 0), (usize::MAX, 0));
            for row in 0..height {
                for column in 0..width {
                    let pixel = &bytes[(row * width + column) * 3..][..3];
                    if pixel[1] > 40 && pixel[1] > pixel[0].saturating_add(30) {
                        rows = (rows.0.min(row), rows.1.max(row));
                        columns = (columns.0.min(column), columns.1.max(column));
                    }
                }
            }
            assert!(rows.0 <= rows.1, "frame {frame}: no term");
            // A pixel for the edges of lines.
            let filled = ((rows.1 - rows.0 + 2) as f64 / room.0)
                .max((columns.1 - columns.0 + 2) as f64 / room.1);
            assert!(filled >= 0.5, "frame {frame}: the term fills {filled} of the room");
            least = least.min(filled);
        }
        assert!(least < 0.9, "{least}");
    }

    #[test]
    fn presence_fades_in_and_out() {
        let second = |value| Seconds::new(value).unwrap();
        assert_eq!(presence(second(0.5), second(1.0), None, second(1.0)), 0.0);
        assert_eq!(presence(second(1.5), second(1.0), None, second(1.0)), 0.5);
        assert_eq!(presence(second(3.0), second(1.0), Some(second(2.5)), second(1.0)), 0.5);
        assert_eq!(presence(second(1.0), second(1.0), None, Seconds::ZERO), 1.0);
    }
}
