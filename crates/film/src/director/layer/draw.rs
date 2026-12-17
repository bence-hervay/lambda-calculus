//! Drawing a layer at a frame through its camera's view: its picture,
//! a card's display in blocks, the ground and frame it stands on, a card's
//! texts and its captions, composed onto the frame.

use lambda_diagram::Layouter;
use lambda_term::TermId;

use super::display::{contrasted, diagram_box, ground_pixels, lay_blocks, page_colours};
use super::frame::Frame;
use super::place::landed;
use super::regions::widest_on_layer;
use super::target::Target;
use super::{Context, Drawing, LayerState, Slot, source_failed};
use crate::camera::View;
use crate::colour::Rgb;
use crate::director::card::{Counts, Lettering, Writing, write_texts};
use crate::director::framed::{Colouring, draw_framed};
use crate::director::{FilmError, presence};
use crate::motion::{Mapping, outline, paint};
use crate::picture::{Label, PictureBox};
use crate::raster::{Accumulator, Canvas, ScreenRect};
use crate::source::{BlockPlace, Reduction};
use crate::storyboard::{Layer, Motion, Place, StepStyle, Storyboard};
use crate::time::{Seconds, progress};

/// How long before it takes off a flying layer has turned to the colour
/// of the region it flies onto.
const CODING_LEAD: Seconds = Seconds::milliseconds(200);

/// What a layer shows at a frame, once its camera has looked: what it
/// looks at, its view, the box of a card's finished term, and the steps
/// counted.
pub(super) struct Shown {
    pub(super) target: Target,
    pub(super) view: View,
    pub(super) finished: Option<PictureBox>,
    pub(super) counted: u64,
}

/// Where a layer is laid on the frame and how much of it shows.
#[derive(Clone, Copy, Debug)]
pub(super) struct Laid {
    /// Its top left on the frame.
    pub(super) corner: (i64, i64),
    /// Its width and height.
    pub(super) size: (u32, u32),
    /// How much of it shows, as it appears, leaves and lands.
    pub(super) opacity: f32,
    /// The colour of the region it flies onto, and how far it has turned
    /// to it.
    pub(super) coded: (Rgb, f32),
}

impl LayerState {
    /// Draws `layer` at `frame` as `shown` says, onto the canvas of
    /// `context`.
    pub(super) fn draw(
        &mut self,
        (layer, slot): (&Layer, &mut Slot),
        frame: &Frame,
        shown: Shown,
        context: Context<'_>,
    ) -> Result<(), FilmError> {
        let Context { storyboard, layouter, accumulator, canvas, text, captions, .. } = context;
        let (film, rectangle, view) = (frame.film, frame.place.rectangle, shown.view);
        let width = rectangle.width.round().max(1.0) as u32;
        let height = rectangle.height.round().max(1.0) as u32;
        accumulator.reset(width, height);
        let (across, down) = view.scales(rectangle);
        let mapping = Mapping { left: view.left, top: view.top, across, down };
        self.see_regions(layer, mapping, rectangle, (width, height));
        let plain = layer.tint.unwrap_or(film.plain);
        let size = (f64::from(width), f64::from(height));
        let drawing = shown.target.drawing;
        let (drawing, amount) =
            self.card_drawing((layer, &*slot), frame, drawing, (mapping, size), accumulator);
        // Where a page's display's diagram lies on the layer.
        let mut diagram = None;
        match drawing {
            None => {}
            Some(Drawing::Moving) => {
                paint(&self.inks, mapping, accumulator);
                if let StepStyle::Move(Motion { outline: Some(colour), .. }) = layer.style {
                    outline(&self.inks, colour, mapping, accumulator);
                }
            }
            Some(Drawing::Framed { term }) => {
                let looked = (term, view, &*shown.target.marks);
                let onto = ((width, height), mapping, plain);
                self.draw_through_frame((layer, &*slot), looked, onto, layouter, accumulator)?;
            }
            Some(Drawing::Screen) => {
                diagram =
                    Some(self.draw_screen((layer, &mut *slot), frame, mapping, accumulator)?);
            }
            Some(Drawing::Pictures { current, next }) => {
                let pictures = (current, next);
                self.draw_pictures(slot, frame, pictures, (mapping, height, plain), accumulator);
            }
        }
        self.draw_averaged((layer, &*slot), frame, (mapping, plain), accumulator);
        let opacity = presence(
            frame.time.real,
            (layer.appearance.enter, layer.appearance.leave),
            layer.appearance.fade,
            film.tempo.easing,
        ) * frame.place.flown.map_or(1.0, landed);
        let coded = coded(layer, storyboard, frame);
        accumulator.tint(coded.0, coded.1);
        let corner = (rectangle.left.round() as i64, rectangle.top.round() as i64);
        let laid = Laid { corner, size: (width, height), opacity, coded };
        let strength = amount * frame.time.inside;
        stand_on_ground(layer, frame, (laid, diagram, strength), canvas, accumulator);
        // A card's term is drawn over its texts, but for the result, which
        // moves over it: what moves goes over what stands still, and no
        // text covers a term.
        let finished = shown.finished.map(|whole| on_layer(whole, mapping));
        let counts = self.steps.map(|most| {
            let steps = shown.counted.max(frame.time.reached).min(most);
            Counts { steps, bits: slot.bits_of(slot.base + steps) }
        });
        let card_rectangle =
            ScreenRect { width: f64::from(width), height: f64::from(height), ..rectangle };
        let inside = frame.time.inside;
        if let Some(card) = &layer.card {
            let writing = Writing {
                canvas: &mut *canvas,
                scratch: &mut self.lettering,
                text,
                tempo: film.tempo,
                finished,
                rectangle: card_rectangle,
                opacity: (opacity, inside),
                counts,
                widest: frame.time.widest,
                tint: coded,
                plain: film.plain,
            };
            write_texts(card, frame.time.local, Lettering::Under, writing);
        }
        canvas.compose(accumulator, corner, opacity * amount * inside);
        self.write_captions(layer, frame, laid, (canvas, text), captions);
        if let Some(card) = &layer.card {
            let writing = Writing {
                canvas,
                scratch: &mut self.lettering,
                text,
                tempo: film.tempo,
                finished,
                rectangle: card_rectangle,
                opacity: (opacity, inside),
                counts,
                widest: frame.time.widest,
                tint: coded,
                plain: film.plain,
            };
            write_texts(card, frame.time.local, Lettering::Over, writing);
        }
        Ok(())
    }

    /// Notes where on the frame each region `layer` colours shows through
    /// `mapping`, for a layer at `rectangle`, `size` pixels.
    fn see_regions(
        &mut self,
        layer: &Layer,
        mapping: Mapping,
        rectangle: ScreenRect,
        (width, height): (u32, u32),
    ) {
        self.seen_regions.clear();
        for &(region, _) in &layer.regions {
            let pieces = self
                .regions
                .iter()
                .zip(&self.region_names)
                .filter(|&(_, &(name, _))| name == region)
                .map(|(&area, _)| area);
            if let Some((piece, in_view)) = widest_on_layer(pieces, mapping, (width, height)) {
                let seen = ScreenRect {
                    left: rectangle.left + piece.left,
                    top: rectangle.top + piece.top,
                    width: piece.right - piece.left,
                    height: piece.bottom - piece.top,
                };
                self.seen_regions.push((region, seen, in_view));
            }
        }
    }

    /// Draws the state `term`, too large to draw whole, through `view`
    /// onto a layer `size` pixels, at the scales of `mapping`, in `plain`
    /// but for the parts `marks` colours and the regions, each counted
    /// where it lights the picture.
    fn draw_through_frame(
        &self,
        (layer, slot): (&Layer, &Slot),
        (term, view, marks): (TermId, View, &[(TermId, Rgb)]),
        (size, mapping, plain): ((u32, u32), Mapping, Rgb),
        layouter: &mut Layouter,
        accumulator: &mut Accumulator,
    ) -> Result<(), FilmError> {
        let store = slot.reduction.store();
        let shape = (size, (mapping.across, mapping.down));
        let marks: Vec<(TermId, Rgb)> = marks.iter().chain(&self.region_parts).copied().collect();
        let colouring = Colouring { plain, marks: &marks };
        draw_framed(layouter, (store, term), view, shape, &colouring, layer.tone, accumulator)
            .map_err(|error| FilmError::Frame { layer: layer.name.clone(), error: Box::new(error) })
    }

    /// Draws a page's screen at `frame`: its display's diagram in blocks,
    /// the grid's and those around it, first as the share of each its
    /// lines light, then as bright as its calibration shows them, perhaps
    /// turned to a colour, each piece of text lit in the colour of the new
    /// as the layer says. The box of the diagram on the layer.
    fn draw_screen(
        &self,
        (layer, slot): (&Layer, &mut Slot),
        frame: &Frame,
        mapping: Mapping,
        accumulator: &mut Accumulator,
    ) -> Result<PictureBox, FilmError> {
        let (film, local) = (frame.film, frame.time.local);
        let plain = layer.tint.unwrap_or(film.plain);
        let base = slot.base;
        let Reduction::Page(page) = &mut slot.reduction else {
            unreachable!("a screen is a page's")
        };
        // Each piece of text the page writes is lit in the colour of the
        // new, which fades to the layer's: the page that wrote each pixel,
        // and the colour of each page.
        let lighting = match (layer.newest, self.schedule.as_ref()) {
            (Some(newest), Some(schedule)) => {
                let shown = |frame| page.page_at(base + schedule.at(frame).counted());
                let tempo = (film.rate, film.tempo.easing);
                let colours = page_colours(shown, frame.time.frame, (newest, plain), tempo);
                Some((page.writers().map_err(source_failed(layer))?.to_vec(), colours))
            }
            (None, _) | (_, None) => None,
        };
        let stretched = layer
            .stretch
            .map_or(1.0, |stretch| progress(local, stretch.at, stretch.over, stretch.easing));
        let contrasted = contrasted(layer, local);
        let turned = layer.turn.map_or(0.0, |turn| {
            let to = progress(local, turn.at, turn.over, turn.easing);
            let back = turn.back.map_or(0.0, |(at, over)| progress(local, at, over, turn.easing));
            (to * (1.0 - back)) as f32
        });
        let blocks = page.current().1;
        let hue = |place: BlockPlace| {
            let hue = match (&lighting, place) {
                (Some((writers, colours)), BlockPlace::Grid(index)) => {
                    colours.get(writers[index].index()).copied().unwrap_or(plain)
                }
                _ => plain,
            };
            layer.turn.map_or(hue, |turn| hue.blended(turn.colour, turned))
        };
        let levels = (stretched, contrasted, 1.0);
        lay_blocks(blocks, (mapping, (0.0, 0.0)), levels, hue, accumulator);
        Ok(diagram_box(blocks, (mapping, (0.0, 0.0))))
    }

    /// Draws the pictures `current` and `next`, kept in `slot`, mixed as
    /// `frame` says, through `mapping` onto a layer `height` pixels high,
    /// the runs of each mark in its colour and the rest in `plain`.
    fn draw_pictures(
        &self,
        slot: &Slot,
        frame: &Frame,
        (current, next): (usize, Option<usize>),
        (mapping, height, plain): (Mapping, u32, Rgb),
        accumulator: &mut Accumulator,
    ) {
        let moment = &frame.time.moment;
        let Mapping { left: view_left, top: view_top, across, down } = mapping;
        let colour = |label: Label| match label.mark_number() {
            Some(mark) => self.colours.get(mark).copied().unwrap_or(plain),
            None => plain,
        };
        let mut shown = vec![(current, 1.0 - moment.towards_next, moment.settled)];
        if let Some(next) = next {
            shown.push((next, moment.towards_next, 0.0));
        }
        for (picture, weight, settled) in shown {
            let picture = &slot.pictures[picture].2;
            for run in picture.runs() {
                let top = (f64::from(run.row) - view_top) * down;
                let bottom = top + down;
                if bottom <= 0.0 || top >= f64::from(height) {
                    continue;
                }
                let left = (f64::from(run.start) - view_left) * across;
                let right = (f64::from(run.end) - view_left) * across;
                let ink = colour(run.arrival).mixed(colour(run.departure), settled);
                accumulator.add_rectangle((left, top), (right, bottom), ink, weight);
            }
        }
    }
}

/// The colour of the region a card that flies onto a region of a run
/// turns to before it takes off, and carries there, and how far it has
/// turned at `frame`; none for a layer that does not fly.
fn coded(layer: &Layer, storyboard: &Storyboard, frame: &Frame) -> (Rgb, f32) {
    let film = frame.film;
    layer
        .fly
        .and_then(|flight| {
            let regions = &storyboard.layers[flight.to.0].regions;
            let colour = regions.iter().find(|(region, _)| *region == flight.region)?.1;
            let lead = film.tempo.long.get() + CODING_LEAD.get();
            let starts = Seconds::new((flight.at.get() - lead).max(0.0))?;
            let amount = progress(frame.time.real, starts, film.tempo.long, film.tempo.easing);
            Some((colour, amount as f32))
        })
        .unwrap_or((film.plain, 0.0))
}

/// Lays a layer that does not fill the screen, or is given a border of
/// its own, on the background, `laid` as it is, in its frame or, until it
/// moves, under its page's display `diagram` alone, its picture as strong
/// as `strength`: with a thin frame around it, its four sides apart so
/// that what is behind shows through a layer that is fading in.
fn stand_on_ground(
    layer: &Layer,
    frame: &Frame,
    (laid, diagram, strength): (Laid, Option<PictureBox>, f32),
    canvas: &mut Canvas,
    accumulator: &Accumulator,
) {
    if layer.place == Place::Full && layer.border.is_none() {
        return;
    }
    let (film, real) = (frame.film, frame.time.real);
    let (corner, opacity, coded) = (laid.corner, laid.opacity, laid.coded);
    let moved = layer
        .moves
        .first()
        .map_or(0.0, |first| progress(real, first.at, first.over, film.tempo.easing));
    let (ground, bordered) = ground_pixels(layer.ground, diagram, laid.size, moved);
    canvas.underlay(accumulator, (corner, ground), film.background, (opacity, strength));
    let near = (corner.0 + ground.near.0, corner.1 + ground.near.1);
    let far = (corner.0 + ground.far.0, corner.1 + ground.far.1);
    let border = i64::from(film.border_width);
    let (left, top) = (near.0 - border, near.1 - border);
    let (right, bottom) = (far.0 + border, far.1 + border);
    for (from, to) in [
        ((left, top), (right, near.1)),
        ((left, far.1), (right, bottom)),
        ((left, near.1), (near.0, far.1)),
        ((far.0, near.1), (right, far.1)),
    ] {
        let (colour, strength) = layer.border.map_or((film.plain, 0.6), |border| (border, 1.0));
        let colour = colour.blended(coded.0, coded.1);
        canvas.blend_rectangle(from, to, colour, strength * bordered as f32 * opacity);
    }
}

/// The box `whole` of the picture on the layer through `mapping`.
fn on_layer(whole: PictureBox, mapping: Mapping) -> PictureBox {
    let (left, top) =
        ((whole.left - mapping.left) * mapping.across, (whole.top - mapping.top) * mapping.down);
    PictureBox {
        left,
        top,
        right: left + (whole.right - whole.left) * mapping.across,
        bottom: top + (whole.bottom - whole.top) * mapping.down,
    }
}
