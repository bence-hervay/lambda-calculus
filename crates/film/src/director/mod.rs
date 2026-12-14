//! The director: frame by frame, every layer's reduction taken as far as
//! its schedule says, its camera moved, its picture drawn, the overlays
//! written, and the frame handed out in sRGB.

mod layer;
mod moving;

use std::fmt;

use lambda_diagram::{Layouter, PixelLimit, Style};
use lambda_library::{Library, StandardLibrary};
use lambda_term::TermId;

use self::layer::{LayerState, Slot};
use crate::colour::SrgbTable;
use crate::picture::PictureError;
use crate::raster::{Accumulator, Canvas, TextWriter};
use crate::schedule::ScheduleError;
use crate::source::{SourceError, StepLimit, SteppedTerm};
use crate::storyboard::{Corner, Engine, LayerIndex, MarkRule, SourceSpec, Storyboard};
use crate::time::{FrameIndex, Seconds};

/// The most pixels a picture drawn whole may have: two bytes a pixel are
/// held while it is labelled.
pub const PICTURE_LIMIT: PixelLimit = PixelLimit::pixels(1 << 25);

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
    /// A layer's picture could not be drawn.
    Picture {
        /// The layer.
        layer: String,
        /// Why.
        error: PictureError,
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
            Self::Picture { layer, error } => write!(formatter, "layer {layer}: {error}"),
            Self::Motion { layer, error } => write!(formatter, "layer {layer}: {error}"),
        }
    }
}

impl std::error::Error for FilmError {}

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
        let needs_library =
            storyboard.layers.iter().any(|layer| matches!(layer.source, SourceSpec::Term { .. }));
        let library: Option<Library> = needs_library.then(|| StandardLibrary::new().library);
        let mut slots = Vec::new();
        let mut layers: Vec<LayerState> = Vec::new();
        for (index, layer) in storyboard.layers.iter().enumerate() {
            let slot = match &layer.source {
                SourceSpec::Term { text, engine: Engine::Stepper(strategy) } => {
                    let library = library.as_ref().expect("loaded for a term");
                    let term = SteppedTerm::new(
                        text,
                        library.store().clone(),
                        library,
                        *strategy,
                        StepLimit::DEFAULT,
                    )
                    .map_err(|error| FilmError::Source { layer: layer.name.clone(), error })?;
                    slots.push(Slot::new(term));
                    slots.len() - 1
                }
                SourceSpec::Same(LayerIndex(other)) => layers[*other].slot,
            };
            let mut marks: Vec<(MarkRule, Option<TermId>)> = Vec::new();
            for mark in &layer.marks {
                let term = match &mark.rule {
                    MarkRule::Term(text) => {
                        let library = library.as_ref().expect("loaded for a term");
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
            layers.push(LayerState::new(index, slot, marks, colours, storyboard.film.plain));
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
            let state = &mut self.layers[index];
            let slot = &mut self.slots[state.slot];
            let context = layer::Context {
                storyboard: &self.storyboard,
                layouter: &mut self.layouter,
                accumulator: &mut self.accumulator,
                canvas: &mut self.canvas,
                text: &self.text,
            };
            state.advance(layer, slot, local, draw, context)?;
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
        let total: u64 = self.slots.iter().map(|slot| slot.shown).sum();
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
    fn presence_fades_in_and_out() {
        let second = |value| Seconds::new(value).unwrap();
        assert_eq!(presence(second(0.5), second(1.0), None, second(1.0)), 0.0);
        assert_eq!(presence(second(1.5), second(1.0), None, second(1.0)), 0.5);
        assert_eq!(presence(second(3.0), second(1.0), Some(second(2.5)), second(1.0)), 0.5);
        assert_eq!(presence(second(1.0), second(1.0), None, Seconds::ZERO), 1.0);
    }
}
