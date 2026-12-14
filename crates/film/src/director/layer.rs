//! One layer at one frame: its reduction, its camera, its picture.

use lambda_diagram::Layouter;
use lambda_term::TermId;

use super::{FilmError, PICTURE_LIMIT, presence};
use crate::camera::{View, between, fit, follow};
use crate::colour::Rgb;
use crate::picture::{Label, Picture, PictureBox};
use crate::raster::{Accumulator, Canvas, ScreenRect, TextWriter};
use crate::schedule::Schedule;
use crate::source::SteppedTerm;
use crate::storyboard::{
    CameraTarget, CaptionPosition, Corner, Layer, MarkRule, Place, ShotIndex, Storyboard,
};
use crate::time::{Seconds, progress};

/// A reduction, shared by the layers that show it.
pub(super) struct Slot {
    pub(super) reduction: SteppedTerm,
    /// The beta-steps shown when the shot it is now in started.
    base: u64,
    /// That shot.
    base_shot: Option<ShotIndex>,
    /// The most beta-steps shown so far.
    pub(super) shown: u64,
    /// Pictures drawn lately: the layer, the state and the picture.
    pictures: Vec<(usize, u64, Picture)>,
}

impl Slot {
    pub(super) fn new(reduction: SteppedTerm) -> Self {
        Self { reduction, base: 0, base_shot: None, shown: 0, pictures: Vec::new() }
    }
}

/// What the director lends a layer to draw with.
pub(super) struct Context<'a> {
    pub(super) storyboard: &'a Storyboard,
    pub(super) layouter: &'a mut Layouter,
    pub(super) accumulator: &'a mut Accumulator,
    pub(super) canvas: &'a mut Canvas,
    pub(super) text: &'a TextWriter,
}

/// What a layer keeps from one frame to the next.
pub(super) struct LayerState {
    index: usize,
    pub(super) slot: usize,
    marks: Vec<(MarkRule, Option<TermId>)>,
    colours: Vec<Rgb>,
    schedule: Option<Schedule>,
    view: Option<View>,
    /// The camera key in force, and the view when it took over.
    key: Option<(usize, View)>,
    last: Seconds,
}

/// The pictures a layer keeps at most, of the states it shows lately.
const KEPT_PICTURES: usize = 6;

impl LayerState {
    pub(super) fn new(
        index: usize,
        slot: usize,
        marks: Vec<(MarkRule, Option<TermId>)>,
        colours: Vec<Rgb>,
    ) -> Self {
        Self {
            index,
            slot,
            marks,
            colours,
            schedule: None,
            view: None,
            key: None,
            last: Seconds::ZERO,
        }
    }

    /// The rectangle of the frame the layer is in.
    fn rectangle(layer: &Layer, storyboard: &Storyboard) -> ScreenRect {
        let size = storyboard.film.size;
        let (width, height) = (f64::from(size.width), f64::from(size.height));
        match layer.place {
            Place::Full => ScreenRect { left: 0.0, top: 0.0, width, height },
            Place::Inset { corner, fraction } => {
                let inset_width = (width * fraction).round();
                let inset_height = (inset_width * height / width).round();
                let margin = (height / 30.0).round();
                let left = match corner {
                    Corner::TopLeft | Corner::BottomLeft => margin,
                    Corner::TopRight | Corner::BottomRight => width - margin - inset_width,
                };
                let top = match corner {
                    Corner::TopLeft | Corner::TopRight => margin,
                    Corner::BottomLeft | Corner::BottomRight => height - margin - inset_height,
                };
                ScreenRect { left, top, width: inset_width, height: inset_height }
            }
        }
    }

    /// The picture of `state` with this layer's marks, drawn or kept.
    fn picture(
        &self,
        layer: &Layer,
        slot: &mut Slot,
        state: u64,
        layouter: &mut Layouter,
    ) -> Result<usize, FilmError> {
        if let Some(found) =
            slot.pictures.iter().position(|(owner, kept, _)| *owner == self.index && *kept == state)
        {
            return Ok(found);
        }
        let paints = slot.reduction.paints(state, &self.marks);
        let term = slot.reduction.state(state);
        let picture = Picture::new(layouter, slot.reduction.store(), term, &paints, PICTURE_LIMIT)
            .map_err(|error| FilmError::Picture { layer: layer.name.clone(), error })?;
        if slot.pictures.len() >= KEPT_PICTURES {
            slot.pictures.remove(0);
        }
        slot.pictures.push((self.index, state, picture));
        Ok(slot.pictures.len() - 1)
    }

    /// The box of mark `mark` in `picture`, or the whole picture if the
    /// mark is not in it.
    fn target(picture: &Picture, mark: Option<usize>) -> PictureBox {
        mark.and_then(|mark| picture.mark_box(mark)).unwrap_or_else(|| picture.whole())
    }

    pub(super) fn advance(
        &mut self,
        layer: &Layer,
        slot: &mut Slot,
        local: Seconds,
        draw: bool,
        context: Context<'_>,
    ) -> Result<(), FilmError> {
        let Context { storyboard, layouter, accumulator, canvas, text } = context;
        let film = storyboard.film;
        let shot = &storyboard.shots[layer.shot.0];
        if slot.base_shot != Some(layer.shot) {
            slot.base = slot.shown;
            slot.base_shot = Some(layer.shot);
        }
        let failed = |error| FilmError::Source { layer: layer.name.clone(), error };
        if self.schedule.is_none() {
            let total = slot.reduction.total().map_err(failed)?;
            let remaining = total.saturating_sub(slot.base);
            let schedule =
                Schedule::new(layer.steps, layer.fade, shot.length, film.rate, Some(remaining))
                    .map_err(|error| FilmError::Schedule { layer: layer.name.clone(), error })?;
            self.schedule = Some(schedule);
        }
        let frame = film.rate.frames_in(local);
        let moment = self.schedule.as_ref().expect("made above").at(frame);
        let state = slot.base + moment.state;
        slot.reduction.reach(state + 1).map_err(failed)?;
        slot.shown = slot.shown.max(slot.base + moment.counted());

        // The camera.
        let rectangle = Self::rectangle(layer, storyboard);
        let current = self.picture(layer, slot, state, layouter)?;
        let next = if moment.towards_next > 0.0 {
            Some(self.picture(layer, slot, state + 1, layouter)?)
        } else {
            None
        };
        let key_index = layer.cameras.iter().rposition(|key| key.at <= local).unwrap_or(0);
        let key = &layer.cameras[key_index];
        let mark = match &key.target {
            CameraTarget::Whole => None,
            CameraTarget::Mark(name) => layer.marks.iter().position(|mark| &mark.name == name),
        };
        let mut wanted = Self::target(&slot.pictures[current].2, mark);
        if let Some(next) = next {
            wanted = wanted.union(Self::target(&slot.pictures[next].2, mark));
        }
        let target = fit(wanted, rectangle, key.fit, key.margin);
        let view = match self.view {
            None => {
                self.key = Some((key_index, target));
                target
            }
            Some(view) => {
                // A key that takes over starts from the view the camera has.
                let from = match self.key {
                    Some((known, from)) if known == key_index => from,
                    _ => {
                        self.key = Some((key_index, view));
                        view
                    }
                };
                if local.get() < key.at.get() + key.over.get() {
                    between(from, target, progress(local, key.at, key.over, key.easing))
                } else {
                    follow(view, target, local.since(self.last).get(), layer.follow.get())
                }
            }
        };
        self.view = Some(view);
        self.last = local;
        if !draw {
            return Ok(());
        }

        // The pictures.
        let width = rectangle.width.round().max(1.0) as u32;
        let height = rectangle.height.round().max(1.0) as u32;
        accumulator.reset(width, height);
        let (across, down) = view.scales(rectangle);
        let colour = |label: Label| match label.mark_number() {
            Some(mark) => self.colours.get(mark).copied().unwrap_or(film.plain),
            None => film.plain,
        };
        let mut shown = vec![(current, 1.0 - moment.towards_next, moment.settled)];
        if let Some(next) = next {
            shown.push((next, moment.towards_next, 0.0));
        }
        for (picture, weight, settled) in shown {
            let picture = &slot.pictures[picture].2;
            for run in picture.runs() {
                let top = (f64::from(run.row) - view.top) * down;
                let bottom = top + down;
                if bottom <= 0.0 || top >= f64::from(height) {
                    continue;
                }
                let left = (f64::from(run.start) - view.left) * across;
                let right = (f64::from(run.end) - view.left) * across;
                let ink = colour(run.arrival).mixed(colour(run.departure), settled);
                accumulator.add_rectangle((left, top), (right, bottom), ink, weight);
            }
        }
        let opacity =
            presence(local, layer.appearance.enter, layer.appearance.leave, layer.appearance.fade);
        let corner = (rectangle.left.round() as i64, rectangle.top.round() as i64);
        if layer.place != Place::Full {
            let far = (corner.0 + i64::from(width), corner.1 + i64::from(height));
            let border = 2;
            canvas.blend_rectangle(
                (corner.0 - border, corner.1 - border),
                (far.0 + border, far.1 + border),
                film.plain,
                0.6 * opacity,
            );
            canvas.blend_rectangle(corner, far, film.background, opacity);
        }
        canvas.compose(accumulator, corner, opacity);

        // The captions.
        for caption in &layer.captions {
            let fade = Seconds::new(0.35).expect("a time");
            let leave = Seconds::new((caption.to.get() - fade.get()).max(caption.from.get()));
            let amount = presence(local, caption.from, leave, fade) * opacity;
            if amount <= 0.0 {
                continue;
            }
            let scale = film.text_scale;
            let text_width = text.width(&caption.text, scale);
            let left = corner.0 + (i64::from(width) - text_width) / 2;
            let gap = i64::from(height) / 18;
            let top = match caption.position {
                CaptionPosition::Top => corner.1 + gap,
                CaptionPosition::Bottom => corner.1 + i64::from(height) - gap - text.height(scale),
            };
            text.write(
                canvas,
                &caption.text,
                (left, top),
                scale,
                Rgb::WHITE,
                film.background,
                amount,
            );
        }
        Ok(())
    }
}
