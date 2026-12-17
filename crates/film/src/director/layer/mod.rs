//! One layer at one frame: its reduction, its camera, its picture.

mod captions;
mod cards;
mod display;
mod draw;
mod frame;
mod motion;
mod place;
mod regions;
mod slot;
mod target;
mod view;

use lambda_diagram::Layouter;
use lambda_term::TermId;

use self::draw::Shown;
use self::frame::Frame;
use super::card::Widest;
use super::{FilmError, PICTURE_LIMIT};
use crate::camera::View;
use crate::colour::Rgb;
use crate::motion::{Ink, Part, StepColours};
use crate::picture::{Picture, PictureBox};
use crate::raster::{Accumulator, Canvas, ScreenRect, TextWriter};
use crate::schedule::Schedule;
use crate::source::{Blocks, Reduction, SourceError};
use crate::storyboard::{CopyTint, Layer, MarkRule, RunRegion, Storyboard};
use crate::time::Seconds;

pub(super) use self::captions::{PendingCaption, caption_tops};
pub(super) use self::slot::{Slot, most_bits};

/// How a layer draws its reduction at a frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Drawing {
    /// A step in motion, or a state held still, as lines.
    Moving,
    /// The pictures of a state and of the next, mixed.
    Pictures { current: usize, next: Option<usize> },
    /// A term too large to draw whole, through a frame.
    Framed { term: TermId },
    /// The screen of a page.
    Screen,
}

/// How a frame goes through a layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Pass {
    /// Drawn.
    Draw,
    /// Gone through without being drawn: its reduction and its camera move
    /// as if it had been.
    Skip,
    /// Only counted, on the way to a frame that does not need its camera
    /// moved through this one: its shot is over by then, and its count of
    /// beta-steps is all of it shown again, or its camera, a card's, keeps
    /// nothing from one frame to the next.
    Count,
}

/// What the director lends a layer to draw with.
pub(super) struct Context<'a> {
    pub(super) storyboard: &'a Storyboard,
    pub(super) layouter: &'a mut Layouter,
    pub(super) accumulator: &'a mut Accumulator,
    pub(super) canvas: &'a mut Canvas,
    pub(super) text: &'a TextWriter,
    /// Where on the frame the region the layer flies to shows now, if it
    /// flies and the region is in view.
    pub(super) landing: Option<ScreenRect>,
    /// The captions on regions of the frame's layers, which the director
    /// writes once it knows what else they must keep clear of.
    pub(super) captions: &'a mut Vec<PendingCaption>,
}

/// What a layer keeps from one frame to the next.
pub(super) struct LayerState {
    index: usize,
    pub(super) slot: usize,
    marks: Vec<(MarkRule, Option<TermId>)>,
    colours: Vec<Rgb>,
    /// The marks' colours as a motion wears them.
    step_colours: StepColours,
    /// The lines of a motion at the frame drawn last.
    inks: Vec<Ink>,
    /// The regions of a run's term in the frame drawn last, boxes of its
    /// picture.
    regions: Vec<PictureBox>,
    /// What each of those regions is, and its place among the run's.
    region_names: Vec<(RunRegion, usize)>,
    /// The parts of a run's term its regions are, in the colours they are
    /// drawn in at the frame drawn last; none once they have turned white.
    region_parts: Vec<(TermId, Rgb)>,
    /// The middle row of the band a camera on regions held last, and the
    /// key of the camera that held it.
    held: (Option<usize>, Option<f64>),
    /// Where on the frame each region it colours showed last: the part in
    /// view of its widest piece, or the edge of the layer nearest it, and
    /// whether it was in view.
    seen_regions: Vec<(RunRegion, ScreenRect, bool)>,
    /// Where the region it flies to showed last.
    landing: Option<ScreenRect>,
    /// Where a camera on the display found the part of it that becomes
    /// the screen last: held while the run's term holds the display in
    /// pieces.
    display: Option<PictureBox>,
    /// For each position of the first state of a card's term, the words of
    /// its example it is a part of.
    said: Option<Vec<Option<usize>>>,
    /// The box of each of those parts of the first state, its own lines
    /// without what the applications around it lengthen.
    said_boxes: Vec<Option<PictureBox>>,
    /// Which pixels are lit of the display a card's term has become, row
    /// after row, once it is known.
    lit: Option<Vec<bool>>,
    /// The blocks of the interleaved display a card's term has become,
    /// once it has, if it is averaged.
    averaged: Option<Blocks>,
    /// The steps its reduction takes from where it starts, once known.
    steps: Option<u64>,
    schedule: Option<Schedule>,
    pub(super) view: Option<View>,
    /// The widest writing of the film's cards, which a card's title and
    /// counts are scaled to.
    pub(super) widest: Widest,
    /// Where a card's texts are gathered before they are laid on the frame,
    /// apart from its term.
    lettering: Accumulator,
    /// The camera key in force, and the view when it took over.
    key: Option<(usize, View)>,
    last: Seconds,
}

/// The pictures a layer keeps at most, of the states it shows lately.
const KEPT_PICTURES: usize = 6;

/// The pixels of unscii-8 a line of text is high, at scale one.
const FONT_LINE: u32 = 8;

/// The shortest time a step lasts that is shown in motion, eight frames
/// at sixty a second; faster steps are mixed. A time, so that a film
/// previewed at another rate shows the same steps in motion.
const WATCHABLE: f64 = 8.0 / 60.0;

/// What becomes of an error of the reduction of `layer`.
fn source_failed(layer: &Layer) -> impl Fn(SourceError) -> FilmError + '_ {
    move |error| FilmError::Source { layer: layer.name.clone(), error }
}

/// The parts of a motion a camera that follows a mark of `rule` looks at.
fn parts_of(rule: &MarkRule) -> &'static [Part] {
    match rule {
        MarkRule::Redex => &[Part::Redex, Part::Body, Part::Argument],
        MarkRule::Binder | MarkRule::Link => &[Part::Redex],
        MarkRule::Argument => &[Part::Argument],
        MarkRule::Contractum => &[Part::Body, Part::Argument],
        MarkRule::Term(_) | MarkRule::Current => {
            &[Part::Context, Part::Redex, Part::Body, Part::Argument]
        }
    }
}

impl LayerState {
    pub(super) fn new(
        index: usize,
        slot: usize,
        marks: Vec<(MarkRule, Option<TermId>)>,
        colours: Vec<Rgb>,
        (plain, copies): (Rgb, CopyTint),
    ) -> Self {
        let mut step_colours = StepColours {
            plain,
            redex: None,
            binder: None,
            link: None,
            argument: None,
            contractum: None,
            terms: Vec::new(),
            copies,
            carried: None,
            emphasised: Vec::new(),
        };
        for ((rule, term), &colour) in marks.iter().zip(&colours) {
            match (rule, term) {
                (MarkRule::Redex, _) => step_colours.redex = Some(colour),
                (MarkRule::Binder, _) => step_colours.binder = Some(colour),
                (MarkRule::Link, _) => step_colours.link = Some(colour),
                (MarkRule::Argument, _) => step_colours.argument = Some(colour),
                (MarkRule::Contractum, _) => step_colours.contractum = Some(colour),
                (MarkRule::Term(_), Some(term)) => step_colours.terms.push((*term, colour)),
                (MarkRule::Term(_), None) | (MarkRule::Current, _) => {}
            }
        }
        Self {
            index,
            slot,
            marks,
            colours,
            step_colours,
            inks: Vec::new(),
            regions: Vec::new(),
            region_names: Vec::new(),
            region_parts: Vec::new(),
            held: (None, None),
            seen_regions: Vec::new(),
            landing: None,
            display: None,
            said: None,
            said_boxes: Vec::new(),
            lit: None,
            averaged: None,
            steps: None,
            schedule: None,
            view: None,
            widest: Widest::default(),
            lettering: Accumulator::new(0, 0),
            key: None,
            last: Seconds::ZERO,
        }
    }

    /// Whether the colours it carries through its steps, if it carries
    /// any, start all alike.
    #[cfg(test)]
    pub(super) fn carries_alike(&self) -> Option<bool> {
        let carried = self.step_colours.carried.as_ref()?;
        Some(carried.windows(2).all(|pair| pair[0] == pair[1]))
    }

    /// The picture of `state` with this layer's marks, drawn or kept, or
    /// none if it is too large to draw whole.
    fn picture(&self, slot: &mut Slot, state: u64, layouter: &mut Layouter) -> Option<usize> {
        if let Some(found) =
            slot.pictures.iter().position(|(owner, kept, _)| *owner == self.index && *kept == state)
        {
            return Some(found);
        }
        let paints = match &mut slot.reduction {
            Reduction::Stepped(stepped) => stepped.paints(state, &self.marks),
            Reduction::Machine(_) | Reduction::Run(_) | Reduction::Page(_) => Vec::new(),
        };
        let term = slot.reduction.state(state);
        let picture =
            Picture::new(layouter, slot.reduction.store(), term, &paints, PICTURE_LIMIT).ok()?;
        if slot.pictures.len() >= KEPT_PICTURES {
            slot.pictures.remove(0);
        }
        slot.pictures.push((self.index, state, picture));
        Some(slot.pictures.len() - 1)
    }

    /// Where on the frame `region` showed when the layer was last drawn:
    /// the part in view of its widest piece, or if that was out of view,
    /// the edge of the layer nearest it, so that whatever flies to it
    /// heads for where it comes into view.
    pub(super) fn seen(&self, region: RunRegion) -> Option<ScreenRect> {
        self.seen_regions.iter().find(|&&(name, _, _)| name == region).map(|&(_, seen, _)| seen)
    }

    /// The box of mark `mark` in `picture`, or the whole picture if the
    /// mark is not in it.
    fn target(picture: &Picture, mark: Option<usize>) -> PictureBox {
        mark.and_then(|mark| picture.mark_box(mark)).unwrap_or_else(|| picture.whole())
    }

    /// Takes `layer` to the time `local` of its shot, as `pass` says: its
    /// reduction, its count of what it has shown, its camera and, if it is
    /// drawn, its picture on the canvas of `context`.
    pub(super) fn advance(
        &mut self,
        layer: &Layer,
        slot: &mut Slot,
        local: Seconds,
        pass: Pass,
        context: Context<'_>,
    ) -> Result<(), FilmError> {
        let storyboard = context.storyboard;
        let time = self.time(layer, slot, storyboard, local)?;
        // A run's term is read back whole at every state it reaches, which
        // takes a second or so: a frame not drawn only counts.
        if pass != Pass::Draw && matches!(slot.reduction, Reduction::Run(_)) {
            time.count(slot, time.moment.counted());
            return Ok(());
        }
        let place = self.place(layer, slot, storyboard, &time, context.landing)?;
        self.prepare_card(layer, slot, (time.state, pass), context.layouter)?;
        let (motion, watchable) = self.motion(layer, &time.moment);
        let frame = Frame { time, place, motion, watchable, pass, film: storyboard.film };
        // A layer counted counts as its motion would without making it.
        if pass == Pass::Count {
            let counted = self.counted_only(layer, slot, &frame, context.layouter)?;
            frame.time.count(slot, counted);
            return Ok(());
        }
        let (moved, finished) = self.moved(layer, slot, &frame, context.layouter)?;
        let counted = match &moved {
            Some(moved) => frame.time.moment.state + u64::from(moved.landed),
            None => frame.time.moment.counted(),
        };
        frame.time.count(slot, counted);
        let moved = moved.map(|moved| moved.wanted);
        let target = self.looked_at(layer, slot, &frame, moved, context.layouter)?;
        let view = self.view_of(layer, &frame, &target, context.text);
        self.view = Some(view);
        self.last = frame.time.local;
        if pass != Pass::Draw {
            return Ok(());
        }
        let shown = Shown { target, view, finished, counted };
        self.draw((layer, slot), &frame, shown, context)
    }
}

#[cfg(test)]
mod tests {
    use super::regions::in_view;
    use super::*;
    use crate::camera::{fit, glide};
    use crate::director::Director;
    use crate::storyboard::Corner;
    use crate::storyboard::Fit;
    use crate::time::FrameIndex;

    #[test]
    fn a_glide_into_an_actual_size_view_keeps_the_part_of_its_target_it_shows_in_view() {
        let screen = ScreenRect { left: 0.0, top: 0.0, width: 1920.0, height: 1080.0 };
        let whole = PictureBox { left: 0.0, top: 0.0, right: 4.0e6, bottom: 6.0e4 };
        let grid = PictureBox { left: 2.0e6, top: 1000.0, right: 2.0e6 + 25_000.0, bottom: 2368.0 };
        let from = fit(whole, screen, Fit::Squeeze(f64::INFINITY), 0.0);
        let to = fit(grid, screen, Fit::Actual, 0.04);
        // The grid's corner the view at actual size shows, not its middle,
        // which is far off the screen.
        let shown = in_view(grid, to);
        assert_eq!((shown.left, shown.top), (grid.left, grid.top));
        assert_eq!((shown.right, shown.bottom), (to.left + to.width, to.top + to.height));
        assert_eq!(in_view(grid, from), grid);
        let focus = ((shown.left + shown.right) / 2.0, (shown.top + shown.bottom) / 2.0);
        for step in 0..=20 {
            let view = glide(from, to, focus, f64::from(step) / 20.0);
            let inside = |at: f64, start: f64, length: f64| start <= at && at <= start + length;
            assert!(inside(focus.0, view.left, view.width), "{step}: {view:?}");
            assert!(inside(focus.1, view.top, view.height), "{step}: {view:?}");
        }
        // A view that shows none of an area leaves it whole.
        let away = PictureBox { left: -50.0, top: -50.0, right: -10.0, bottom: -10.0 };
        assert_eq!(in_view(away, to), away);
    }

    /// Not true, reduced in three steps from 1s to 2.5s at 60 frames a
    /// second, as a card or as a close-up, alike but for the card's texts.
    fn not_true(card: bool) -> Storyboard {
        let mut text = String::from(
            "film 384x216 60fps\n    background #000000\n    plain #ffffff\n    \
             tempo smooth 0.2s 0.3s\n\
             palette\n    variable 0  argument 220  link 55\n    \
             value 215  operation 0  result 120\n\
             shot cards 5s\nlayer cards/not\n    source exhibit not-true\n    \
             engine stepper\n    beat 1.00s at 0\n    beat 2.50s at all smooth\n    \
             style move hold 16.667% tint mix smoother\n    mark variable redex\n    \
             mark argument argument\n    mark link link\n    \
             camera at 0s fit whole keep margin 6%\n",
        );
        if card {
            text += "    title \"truth values\" at 0s\n    \
                     example at 0.05s spread 0.10s rise 0.20s gather 0.40s white 0.60s\n    \
                     say \"not\" function hue operation\n    \
                     say \"true\" argument 1 hue value\n    \
                     result \"false\" hue result at 2.60s land 2.80s\n    \
                     move at 4.00s to cell 1,1 of 2x2\n";
        }
        crate::storyboard::read(&text).unwrap()
    }

    #[test]
    fn a_card_meets_the_counter_only_in_flight_and_takes_its_band_in_a_shot_that_hides_it() {
        let hidden = crate::storyboard::stories();
        let film = hidden.film;
        let counter = film.counter.expect("the film counts");
        assert_eq!(counter.corner, Corner::TopRight);
        // The film's cards write their own counts, and the shot they are
        // in shows no counter of the film's; shown, it would stand there.
        let cards: Vec<usize> =
            (0..hidden.layers.len()).filter(|&index| hidden.layers[index].card.is_some()).collect();
        let shot = hidden.layers[cards[0]].shot;
        assert!(cards.iter().all(|&index| hidden.layers[index].shot == shot));
        assert_eq!(hidden.counter_in(shot), None);
        let mut counted = hidden.clone();
        counted.shots[shot.0].counter = crate::storyboard::ShotCounter::Film;
        // The counter's two lines, half a line apart, its margin from the
        // top edge, across the whole width whatever it counts.
        let margin = (f64::from(film.size.height) / 30.0).round();
        let band = margin + 2.5 * f64::from(FONT_LINE * counter.scale);
        let mut checked = 0;
        let mut highest = (f64::INFINITY, f64::INFINITY);
        for &index in &cards {
            let layer = &hidden.layers[index];
            let length = hidden.shots[shot.0].length.get();
            for tenth in 0..(length * 10.0) as u32 {
                let local = Seconds::new(f64::from(tenth) / 10.0).unwrap();
                if layer.fly.is_some_and(|flight| local.get() >= flight.at.get()) {
                    continue;
                }
                let shown = LayerState::rectangle(&counted.layers[index], &counted, local);
                assert!(shown.top > band, "{} at {local:?}: {shown:?}", layer.name);
                let free = LayerState::rectangle(layer, &hidden, local);
                assert!(free.top >= margin, "{} at {local:?}: {free:?}", layer.name);
                highest = (highest.0.min(shown.top), highest.1.min(free.top));
                checked += 1;
            }
        }
        assert!(checked > 10_000);
        // Without the counter, the grid's first row reaches up to the
        // margin.
        assert_eq!(highest.1, margin);
        assert!(highest.0 > band);
    }

    #[test]
    fn a_card_s_steps_are_drawn_line_for_line_as_a_close_up_draws_them() {
        let mut card = Director::new(not_true(true)).unwrap();
        let mut close_up = Director::new(not_true(false)).unwrap();
        let mut slid = 0;
        for frame in 0..150 {
            let index = FrameIndex::new(frame);
            card.draw(index).unwrap();
            close_up.draw(index).unwrap();
            if frame < 60 {
                continue;
            }
            let inks = &card.layers[0].inks;
            assert!(!inks.is_empty(), "frame {frame}");
            assert_eq!(inks, &close_up.layers[0].inks, "frame {frame}");
            // In the last step, `true` is applied to nothing that uses it:
            // it slides right by its width as it fades, and the link with
            // it, keeping its length; the binder of the variable that does
            // not occur shrinks to its start; in the others, the link
            // shrinks to nothing as the copy lands on the line it hangs on.
            let fading: Vec<_> = inks
                .iter()
                .filter(|ink| ink.opacity < 1.0 && ink.progress < 1.0)
                .filter(|ink| (f64::from(ink.opacity) - (1.0 - ink.progress)).abs() < 1e-6)
                .collect();
            let slides = |ink: &Ink| {
                let ((left, top), _) = ink.from.ends();
                let ((to_left, to_top), _) = ink.to.ends();
                let by = to_left - left;
                by > 0.0 && to_top == top && ink.to == ink.from.moved_right(by)
            };
            for ink in &fading {
                assert!(
                    slides(ink) || ink.to == ink.from.shrunk_to_start() || ink.to.length() == 0.0,
                    "frame {frame}: {ink:?}"
                );
            }
            slid += fading.iter().filter(|ink| slides(ink)).count();
        }
        // The link and the lines of `true` at least, on some frames.
        assert!(slid >= 4);
    }

    #[test]
    fn a_card_s_finished_term_stays_centred_and_still_from_its_last_step_to_its_move() {
        let mut card = Director::new(not_true(true)).unwrap();
        let views: Vec<View> = (0..240)
            .map(|frame| {
                card.draw(FrameIndex::new(frame)).unwrap();
                card.layers[0].view.unwrap()
            })
            .collect();
        // Still from when the last step lands, before the reduction ends,
        // to the move.
        let moves = 240;
        let still =
            (0..moves).rev().take_while(|&frame| views[frame] == views[moves - 1]).last().unwrap();
        assert!(still <= 150, "still from frame {still}");
        // And it settles there: the frames before differ from it by little.
        let last = views[still];
        for view in &views[still - 3..still] {
            let near = |one: f64, other: f64, size: f64| (one - other).abs() < 0.02 * size;
            assert!(near(view.left, last.left, last.width), "{view:?} {last:?}");
            assert!(near(view.top, last.top, last.height), "{view:?} {last:?}");
            assert!(near(view.width, last.width, last.width), "{view:?} {last:?}");
            assert!(near(view.height, last.height, last.height), "{view:?} {last:?}");
        }
    }

    #[test]
    fn a_camera_move_that_starts_before_the_one_before_ends_goes_on_from_it_without_stopping() {
        // A term held still, its camera, which does not follow, from the
        // whole to an area at its top left, then, half way there, on to
        // one at its right.
        let storyboard = crate::storyboard::read(
            "film 384x216 60fps\n    background #000000\n\
             shot a 3s\nlayer a/term\n    source term \"λf x. f (f (f (f (f (f x)))))\"\n    \
             engine stepper\n    steps hold\n    style fade\n    follow 0s\n    \
             camera at 0s fit whole keep margin 0%\n    \
             camera at 0.5s fit whole area 0,0,8,6 keep margin 0% over 1s\n    \
             camera at 1s fit whole area 16,0,24,6 keep margin 0% over 1s\n",
        )
        .unwrap();
        let mut director = Director::new(storyboard).unwrap();
        let views: Vec<View> = (0..180)
            .map(|frame| {
                director.draw(FrameIndex::new(frame)).unwrap();
                director.layers[0].view.unwrap()
            })
            .collect();
        let middle = |view: &View| (view.left + view.width / 2.0, view.top + view.height / 2.0);
        // Still before the first move and after the second.
        assert!(views[..30].iter().all(|view| *view == views[0]));
        assert!(views[121..].iter().all(|view| *view == views[121]));
        // From frame to frame, never a jump, and between the two moves,
        // where the first would have stopped, always moving.
        for (frame, pair) in views.windows(2).enumerate() {
            let (before, after) = (pair[0], pair[1]);
            let ratio = (after.width / before.width).ln().abs();
            let shift = (middle(&after).0 - middle(&before).0).abs();
            assert!(ratio < 0.2, "frame {frame}: {before:?} {after:?}");
            assert!(shift < 0.1 * before.width.max(after.width) + 1.0, "frame {frame}");
            if (60..90).contains(&frame) {
                assert!(before != after, "frame {frame}: still");
            }
        }
        // It ends on the second area, a view of it at one scale.
        let last = views[179];
        assert!((middle(&last).0 - 20.0).abs() < 1e-6 && (middle(&last).1 - 3.0).abs() < 1e-6);
    }
}
