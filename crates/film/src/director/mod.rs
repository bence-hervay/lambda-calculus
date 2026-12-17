//! The director: frame by frame, every layer's reduction taken as far as
//! its schedule says, its camera moved, its picture drawn, the overlays
//! written, and the frame handed out in sRGB.

mod card;
mod cast;
mod counter;
mod error;
mod framed;
mod layer;
mod moving;
mod notation;
mod unfolding;

use std::fmt;
use std::rc::Rc;

use lambda_diagram::{Layouter, PixelLimit, Style};

use self::cast::Cast;
pub use self::counter::Count;
use self::counter::{BACKDROP, backdrop};
pub use self::error::FilmError;
use self::layer::{LayerState, Pass, PendingCaption, Slot, caption_tops};
use crate::colour::SrgbTable;
use crate::raster::{Accumulator, Canvas, TextWriter};
use crate::source::RecordedRun;
use crate::storyboard::{Layer, Storyboard};
use crate::time::{FrameIndex, Seconds, progress};

/// The most pixels a picture drawn whole may have: two bytes a pixel are
/// held while it is labelled.
pub const PICTURE_LIMIT: PixelLimit = PixelLimit::pixels(1 << 25);

/// How a director makes what it needs before the first frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct DirectorOptions<'a> {
    /// A directory of saved runs, which each run is read from if it was
    /// saved there, and saved in once made if it was not.
    pub saved_runs: Option<&'a std::path::Path>,
    /// The directory of models the files of a run named by relative paths
    /// are under; the current directory if none.
    pub models: Option<&'a std::path::Path>,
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
        let Cast { runs, slots, layers } = Cast::new(&storyboard, options)?;
        let size = storyboard.film.size;
        Ok(Self {
            storyboard,
            runs,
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
                    (crate::colour::Rgb::WHITE, film.background),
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
                        (colour, film.background),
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

/// How much of something that fades in from `enter` over `fade`, and out
/// from `leave` over `fade`, is there at `now`.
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

/// The storyboards the tests of the director share, and what they draw.
#[cfg(test)]
mod examples {
    use super::*;

    /// A card of 12 + 8 in binary, which grows a hundredfold and shrinks
    /// back in a second, far wider than high. Its lines are green, which
    /// no text on the card is.
    pub(super) fn binary_card() -> Storyboard {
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
    pub(super) fn not_true_card() -> Storyboard {
        crate::storyboard::read(
            "film 384x216 30fps\n    background #000000\n    plain #00ff00\n\
             shot a 2.5s\nlayer a/card\n    source exhibit not-true\n    engine stepper\n    \
             beat 0.2s at 0\n    beat 1.2s at all smooth\n    style fade\n    \
             camera at 0s fit whole keep margin 6%\n    \
             title \"Boolean logic\" at 0s\n",
        )
        .unwrap()
    }

    /// A card of Church addition, its term risen from the words of its
    /// example, reduced, held, wound back in a few frames and reduced
    /// again.
    pub(super) const CARD: &str = "film 192x108 30fps\n    background #000000\n    plain #8a8aa0\n\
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

    /// The card above with a counter, and a shot after it whose term goes
    /// a step at a time.
    pub(super) fn two_shots() -> Storyboard {
        let text = CARD.replace("plain #8a8aa0\n", "plain #8a8aa0\n    counter bottom-right\n")
            + "shot after 2s\nlayer after/add\n    \
               source term \"church_add (λf x. f (f x)) (λf x. f x)\"\n    \
               engine stepper normal-order\n    steps each 0.3s\n    \
               style move hold 25% tint mix smoother\n    mark variable redex\n    \
               camera at 0s fit whole keep margin 10%\n    follow 0.4s\n";
        crate::storyboard::read(&text).unwrap()
    }

    /// A few frames from `first` on, drawn by `director`.
    pub(super) fn drawn(director: &mut Director, first: u32) -> Vec<Vec<u8>> {
        (first..first + 4)
            .map(|frame| director.draw(FrameIndex::new(frame)).unwrap().to_vec())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::examples::{drawn, two_shots};
    use super::*;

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
