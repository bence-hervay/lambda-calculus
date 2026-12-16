//! One layer at one frame: its reduction, its camera, its picture.

use std::collections::HashMap;

use lambda_diagram::{Layouter, LocateOptions};
use lambda_library::Encoding;
use lambda_library::components::display::grid::Display;
use lambda_library::components::display::interleaved::Layout as DisplayLayout;
use lambda_library::components::display::pixel::Binary;
use lambda_term::{TermId, TermStore};

use super::card::{
    Counts, Layout, Lettering, Widest, Writing, draw_parts, part_colour, replayed, risen_boxes,
    said_boxes, said_parts, word_boxes, write_texts,
};
use super::counter::BitLengths;
use super::framed::{Colouring, draw_framed};
use super::moving::{Motions, Unmoving};
use super::unfolding::unfold;
use super::{FilmError, PICTURE_LIMIT, presence};
use crate::camera::{LARGEST_PIXEL, View, between, centred, fit, follow, glide, settled};
use crate::colour::Rgb;
use crate::motion::{Ink, Mapping, Part, StepColours, Timing, TreeLimit, outline, paint};
use crate::picture::{Label, Picture, PictureBox};
use crate::raster::{Accumulator, Canvas, PixelBox, ScreenRect, TextWriter};
use crate::schedule::{Key, Moment, Schedule};
use crate::source::{BlockPlace, Blocks, PageNumber, Reduction, Ribbon, RunTerm, SourceError};
use crate::storyboard::{
    CameraKey, CameraTarget, CaptionPosition, CopyTint, Corner, Ground, Layer, MarkRule, Motion,
    Newest, Outcome, Place, RunRegion, ShotIndex, StepStyle, Storyboard,
};
use crate::time::{Easing, FrameRate, Seconds, progress};

/// The places at most at which a region of a run's term is found.
const REGION_OCCURRENCES: u32 = 4;

/// A reduction, shared by the layers that show it.
pub(super) struct Slot {
    pub(super) reduction: Reduction,
    /// The beta-steps shown when the shot it is now in started.
    base: u64,
    /// That shot.
    base_shot: Option<ShotIndex>,
    /// The most beta-steps shown so far.
    pub(super) shown: u64,
    /// How many arguments the component of its term is applied to, if it
    /// is known.
    arguments: Option<u32>,
    /// The cells of the display its term reduces to, if it unfolds into
    /// its screen.
    screen: Option<Ribbon>,
    /// The layout of the interleaved display its term reduces to, if it
    /// draws on one.
    interleaved: Option<DisplayLayout>,
    /// Pictures drawn lately: the layer, the state and the picture.
    pictures: Vec<(usize, u64, Picture)>,
    /// What its steps shown in motion need.
    pub(super) motions: Motions,
    /// The bits of binary lambda calculus of the states it has counted.
    bits: BitLengths,
    /// A second reader of its run's term, which a camera that settles reads
    /// the frames around each with, ahead of it, so that each reader goes
    /// forward as the frames do.
    pub(super) sampler: Option<Box<RunTerm>>,
    /// The sizes of the pictures of states, by their beta-steps, as a
    /// camera that settles has found them.
    sizes: HashMap<u64, (f64, f64)>,
}

impl Slot {
    pub(super) fn new(
        reduction: Reduction,
        (arguments, screen, interleaved): (Option<u32>, Option<Ribbon>, Option<DisplayLayout>),
        limit: TreeLimit,
    ) -> Self {
        Self {
            reduction,
            base: 0,
            base_shot: None,
            shown: 0,
            arguments,
            screen,
            interleaved,
            pictures: Vec::new(),
            motions: Motions::new(limit),
            bits: BitLengths::default(),
            sampler: None,
            sizes: HashMap::new(),
        }
    }

    /// The size of the picture of the state `state` beta-steps in, read
    /// with the sampler, or found before.
    fn sampled_size(
        &mut self,
        state: u64,
        layouter: &mut Layouter,
    ) -> Result<(f64, f64), SourceError> {
        if let Some(&size) = self.sizes.get(&state) {
            return Ok(size);
        }
        let sampler = self.sampler.as_mut().expect("made for a camera that settles");
        sampler.reach(state)?;
        let extent = layouter.extent(sampler.store(), sampler.current());
        let size = (extent.width as f64, extent.height as f64);
        self.sizes.insert(state, size);
        Ok(size)
    }

    /// The bits of binary lambda calculus of the term of `state`, a state
    /// it has reached.
    pub(super) fn bits_of(&mut self, state: u64) -> u64 {
        let term = self.reduction.state(state);
        self.bits.of(self.reduction.store(), term)
    }
}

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

/// A caption on a region, waiting for its place on the frame: the caption
/// `caption` of the layer `layer`, where it would stand, from its top left,
/// how large it is, how far apart it keeps from what it keeps clear of,
/// how low it may go, and how much of it shows.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct PendingCaption {
    pub(super) layer: usize,
    pub(super) caption: usize,
    pub(super) place: (i64, i64),
    pub(super) size: (i64, i64),
    pub(super) gap: i64,
    pub(super) lowest: i64,
    pub(super) amount: f32,
}

/// The tops of `captions`, in order, each where it would stand unless it
/// meets one of `kept_clear`, each a rectangle from its top left to its
/// bottom right, or a caption placed before it, and then straight below
/// what it meets, at the same left, as [`stacked`] places it.
pub(super) fn caption_tops(
    captions: &[PendingCaption],
    kept_clear: &[(i64, i64, i64, i64)],
) -> Vec<i64> {
    let mut written = kept_clear.to_vec();
    captions
        .iter()
        .map(|caption| {
            let top = stacked(&written, caption.place, caption.size, caption.gap, caption.lowest);
            let (left, (width, height)) = (caption.place.0, caption.size);
            written.push((left, top, left + width, top + height));
            top
        })
        .collect()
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

/// Where on a layer the edge of a block `at` pixels of the picture along
/// an axis lies, the view starting at `start` and showing `scale` pixels of
/// the layer to one of the picture: on a whole pixel, if the blocks are
/// `whole`, a pixel of the layer or larger, so that every pixel shows
/// exactly one block's light and none a mix of two, each edge shared by
/// the blocks either side of it; where it falls, for blocks smaller than a
/// pixel, which share pixels.
fn block_edge(at: f64, (start, scale): (f64, f64), whole: bool) -> f64 {
    let edge = (at - start) * scale;
    if whole { edge.round() } else { edge }
}

/// Whether the blocks of `blocks` are a pixel of the layer or larger in
/// the picture that `mapping` maps, and so laid on whole pixels.
fn whole_blocks(blocks: &Blocks, mapping: Mapping) -> bool {
    f64::from(blocks.side) * mapping.across.min(mapping.down) >= 1.0
}

/// The box on the layer that the whole diagram of a display covers, its
/// blocks laid by [`lay_blocks`] with the grid's top left at `origin` in
/// the picture that `mapping` maps: its edges where its outermost blocks'
/// lie.
fn diagram_box(blocks: &Blocks, (mapping, origin): (Mapping, (f64, f64))) -> PictureBox {
    let whole = whole_blocks(blocks, mapping);
    let (left, top, right, bottom) = blocks.bounds;
    let across = |at: f64| block_edge(origin.0 + at, (mapping.left, mapping.across), whole);
    let down = |at: f64| block_edge(origin.1 + at, (mapping.top, mapping.down), whole);
    PictureBox { left: across(left), top: down(top), right: across(right), bottom: down(bottom) }
}

/// The pixels of a layer `size` large that it stands on, when it stands
/// on the background, `moved` of the way through its first move, from the
/// first to the last, and how strong its border is around them: its whole
/// frame, the border at full; or, on its display, those of the box the
/// display's diagram covers, `display`, cut to the frame and growing to it
/// as the layer moves, the border fading in with it.
fn ground_pixels(
    ground: Ground,
    display: Option<PictureBox>,
    (width, height): (u32, u32),
    moved: f64,
) -> (PixelBox, f64) {
    let (width, height) = (f64::from(width), f64::from(height));
    let frame = PictureBox { left: 0.0, top: 0.0, right: width, bottom: height };
    let (ground, strength) = match (ground, display) {
        (Ground::Frame, _) | (Ground::Display, None) => (frame, 1.0),
        (Ground::Display, Some(display)) => {
            let towards = |from: f64, to: f64, most: f64| {
                let from = from.clamp(0.0, most);
                from + (to - from) * moved
            };
            let grown = PictureBox {
                left: towards(display.left, 0.0, width),
                top: towards(display.top, 0.0, height),
                right: towards(display.right, width, width),
                bottom: towards(display.bottom, height, height),
            };
            (grown, moved)
        }
    };
    let pixel = |at: f64| at.round() as i64;
    let near = (pixel(ground.left), pixel(ground.top));
    (PixelBox { near, far: (pixel(ground.right), pixel(ground.bottom)) }, strength)
}

/// Lays every block of a display's diagram over what `accumulator` holds,
/// `cover` of it: the grid's top left at `origin` in the picture that
/// `mapping` maps, each block cut to the diagram, `stretched` of the way
/// from the share of it that its lines light to the brightness its
/// calibration shows it at, and from there `contrasted` of the way to the
/// brightness full contrast shows it at, in the colour `hue` gives a block
/// of its place.
fn lay_blocks(
    blocks: &Blocks,
    (mapping, origin): (Mapping, (f64, f64)),
    (stretched, contrasted, cover): (f64, f64, f32),
    hue: impl Fn(BlockPlace) -> Rgb,
    accumulator: &mut Accumulator,
) {
    if cover <= 0.0 {
        return;
    }
    let (layer_width, layer_height) =
        (f64::from(accumulator.width()), f64::from(accumulator.height()));
    let whole = whole_blocks(blocks, mapping);
    for (place, (left, top, right, bottom), level) in blocks.boxes() {
        let (left, right) = (
            block_edge(origin.0 + left, (mapping.left, mapping.across), whole),
            block_edge(origin.0 + right, (mapping.left, mapping.across), whole),
        );
        let (top, bottom) = (
            block_edge(origin.1 + top, (mapping.top, mapping.down), whole),
            block_edge(origin.1 + bottom, (mapping.top, mapping.down), whole),
        );
        if left >= right || top >= bottom {
            continue;
        }
        if bottom <= 0.0 || top >= layer_height || right <= 0.0 || left >= layer_width {
            continue;
        }
        let density = level.density();
        let calibrated = density + (level.calibrated() - density) * stretched;
        let shown = calibrated + (level.full() - calibrated) * contrasted;
        let colour = hue(place).scaled(shown as f32);
        accumulator.over_rectangle((left, top), (right, bottom), colour, cover);
    }
}

/// How far a display in blocks `layer` shows has risen from the contrast
/// of its calibration to full contrast at `local`, from 0 to 1: none if it
/// does not.
fn contrasted(layer: &Layer, local: Seconds) -> f64 {
    layer
        .contrast
        .map_or(0.0, |contrast| progress(local, contrast.at, contrast.over, contrast.easing))
}

/// The pixels of unscii-8 a line of text is high, at scale one.
const FONT_LINE: u32 = 8;

/// The shortest time a step lasts that is shown in motion, eight frames
/// at sixty a second; faster steps are mixed. A time, so that a film
/// previewed at another rate shows the same steps in motion.
const WATCHABLE: f64 = 8.0 / 60.0;

/// The most bits of binary lambda calculus of any state of the term of
/// `slot`, from the first to the last: what its count of bits is laid out
/// for. It belongs to the reduction alone, not to the frame that first
/// asks.
pub(super) fn most_bits(slot: &mut Slot) -> Result<u64, SourceError> {
    let total = slot.reduction.total()?;
    slot.reduction.reach(total)?;
    let mut most = 0;
    for state in 0..=total {
        most = most.max(slot.bits_of(state));
    }
    Ok(most)
}

/// How far apart, in a layer's time, the frames a camera that settles
/// reads the sizes of are.
const SETTLE_STRIDE: Seconds = Seconds::milliseconds(100);

/// The frames whose sizes a camera that settles over `window` frames
/// reads for frame `frame`: every `stride`-th frame of the layer within
/// the window but the frame itself, in order, so that the frames around
/// one frame are mostly those around the one before.
fn samples_around(frame: u32, window: u32, stride: u32) -> impl Iterator<Item = u32> {
    let first = frame.saturating_sub(window).div_ceil(stride) * stride;
    (first..=frame.saturating_add(window))
        .step_by(stride as usize)
        .filter(move |&sample| sample != frame)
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

    /// The rectangle of the frame the layer is in at `local`, from the
    /// start of the shot: at its place, or on its way to the next.
    pub(super) fn rectangle(layer: &Layer, storyboard: &Storyboard, local: Seconds) -> ScreenRect {
        let mut place = layer.place;
        for step in &layer.moves {
            if local.get() < step.at.get() {
                break;
            }
            let tempo = storyboard.film.tempo;
            let amount = progress(local, step.at, step.over, tempo.easing);
            if amount < 1.0 {
                let from = Self::placed(place, storyboard, layer.shot);
                return flown_to(from, Self::placed(step.to, storyboard, layer.shot), amount);
            }
            place = step.to;
        }
        Self::placed(place, storyboard, layer.shot)
    }

    /// The rectangle of the frame `place` is in shot `shot`.
    fn placed(place: Place, storyboard: &Storyboard, shot: ShotIndex) -> ScreenRect {
        let size = storyboard.film.size;
        let (width, height) = (f64::from(size.width), f64::from(size.height));
        match place {
            Place::Full => ScreenRect { left: 0.0, top: 0.0, width, height },
            Place::Inset { corner, fraction, height: part } => {
                let inset_width = (width * fraction).round();
                let inset_height = match part {
                    Some(part) => (height * part).round(),
                    None => (inset_width * height / width).round(),
                };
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
            Place::Cell { column, row, columns, rows } => {
                let margin = (height / 30.0).round();
                let gap = (height / 45.0).round();
                let cell_width =
                    (width - 2.0 * margin - gap * f64::from(columns - 1)) / f64::from(columns);
                // Room for the film's counter, if the shot shows one, on the
                // side of its corner: its two lines, the half line between
                // them and a gap; its margin at least.
                let (above, below) = match storyboard.counter_in(shot) {
                    None => (margin, margin),
                    Some(counter) => {
                        let band = margin + 2.5 * f64::from(FONT_LINE * counter.scale) + gap;
                        match counter.corner {
                            Corner::TopLeft | Corner::TopRight => (band, margin),
                            Corner::BottomLeft | Corner::BottomRight => (margin, band),
                        }
                    }
                };
                let cell_height =
                    (height - above - below - gap * f64::from(rows - 1)) / f64::from(rows);
                ScreenRect {
                    left: (margin + f64::from(column) * (cell_width + gap)).round(),
                    top: (above + f64::from(row) * (cell_height + gap)).round(),
                    width: cell_width.floor(),
                    height: cell_height.floor(),
                }
            }
        }
    }

    /// The part of `rectangle` the layer's captions, `text_height` pixels
    /// high, leave free.
    fn free_of_captions(
        layer: &Layer,
        rectangle: ScreenRect,
        text_height: i64,
        widest: Widest,
    ) -> ScreenRect {
        if let Some(card) = &layer.card {
            let layout = Layout::new(card, (rectangle.width, rectangle.height), widest);
            let height = rectangle.height - layout.top - layout.bottom;
            return ScreenRect { top: rectangle.top + layout.top, height, ..rectangle };
        }
        let gap = (rectangle.height / 18.0).floor();
        let band = gap * 1.5 + text_height as f64;
        let at = |position| {
            layer
                .captions
                .iter()
                .any(|caption| caption.on.is_none() && caption.position == position)
        };
        let (top, bottom) = (at(CaptionPosition::Top), at(CaptionPosition::Bottom));
        let top_band = if top { band } else { 0.0 };
        let bottom_band = if bottom { band } else { 0.0 };
        let height = rectangle.height - top_band - bottom_band;
        if height < rectangle.height / 3.0 {
            return rectangle;
        }
        ScreenRect { top: rectangle.top + top_band, height, ..rectangle }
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

    pub(super) fn advance(
        &mut self,
        layer: &Layer,
        slot: &mut Slot,
        local: Seconds,
        pass: Pass,
        context: Context<'_>,
    ) -> Result<(), FilmError> {
        let Context { storyboard, layouter, accumulator, canvas, text, landing, captions } =
            context;
        let draw = pass == Pass::Draw;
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
        let shot = &storyboard.shots[layer.shot.0];
        if slot.base_shot != Some(layer.shot) {
            slot.base = slot.shown;
            slot.base_shot = Some(layer.shot);
        }
        let failed = |error| FilmError::Source { layer: layer.name.clone(), error };
        // Its steps count from when it appears.
        let shown_for = shot.length.since(layer.appearance.enter);
        if self.schedule.is_none() {
            let total = slot.reduction.total().map_err(failed)?;
            let remaining = total.saturating_sub(slot.base);
            self.steps = Some(remaining);
            let schedule = if layer.beats.is_empty() {
                Schedule::new(layer.steps, layer.fade, shown_for, film.rate, Some(remaining))
                    .map_err(|error| FilmError::Schedule { layer: layer.name.clone(), error })?
            } else {
                let mut keys = Vec::with_capacity(layer.beats.len());
                for beat in &layer.beats {
                    let position = slot.reduction.position(&beat.position).map_err(failed)?;
                    keys.push(Key {
                        at: beat.at.since(layer.appearance.enter),
                        position: position.saturating_sub(slot.base),
                        pace: beat.pace,
                    });
                }
                Schedule::keyed(&keys, layer.fade, shown_for, film.rate, Some(remaining))
            };
            self.schedule = Some(schedule);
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
        // A run's term is read back whole at every state it reaches, which
        // takes a second or so: a frame not drawn only counts.
        // A layer counts what it shows once it has appeared.
        let appeared = real >= layer.appearance.enter;
        if !draw && matches!(slot.reduction, Reduction::Run(_)) {
            if appeared {
                slot.shown = slot.shown.max(slot.base + moment.counted());
            }
            return Ok(());
        }
        // A step in motion also looks at the step after it, whose parts
        // light up as it settles.
        let ahead =
            u64::from(keeps_states) * if matches!(layer.style, StepStyle::Move(_)) { 2 } else { 1 };
        slot.reduction.reach(state + ahead).map_err(failed)?;
        // A layer in flight moves and shrinks from its place onto the
        // region it flies to.
        if landing.is_some() {
            self.landing = landing;
        }
        let flown = layer.fly.map(|flight| progress(real, flight.at, flight.over, flight.easing));
        let rectangle = match (flown, self.landing) {
            (Some(amount), Some(to)) if amount > 0.0 => {
                flown_to(Self::rectangle(layer, storyboard, real), to, amount)
            }
            _ => Self::rectangle(layer, storyboard, real),
        };
        let key_index = layer.cameras.iter().rposition(|key| key.at <= local).unwrap_or(0);
        let key = &layer.cameras[key_index];
        let mark = match &key.target {
            CameraTarget::Whole | CameraTarget::Regions(_) | CameraTarget::Display => None,
            CameraTarget::Mark(name) => layer.marks.iter().position(|mark| &mark.name == name),
        };
        let mark_target = mark;
        let mut framed_marks: Vec<(TermId, Rgb)> = Vec::new();
        // The keys whose views make this frame's: the last that has
        // arrived, and each after it, still taking over from the one
        // before.
        let moving = |index: usize| {
            let other: &CameraKey = &layer.cameras[index];
            local.get() < other.at.get() + other.over.get()
        };
        let mut chain = key_index;
        while chain > 0 && moving(chain) {
            chain -= 1;
        }
        // The box of the whole term drawn through a frame.
        let mut whole_box = None;

        // A step slow enough to watch moves, and so does a state held
        // still, unless its tree is too large to follow.
        let watchable = moment.step_length.get() >= WATCHABLE;
        let standing = moment.step_length.get() == 0.0;
        // A card's words stand for parts of its term, whose colours are
        // carried through every step, shown in motion however quick.
        if let (Some(card), Reduction::Stepped(stepped), None) =
            (&layer.card, &slot.reduction, &self.said)
            && !card.said.is_empty()
        {
            if let Ok(tree) = slot.motions.tree(stepped, slot.base, layouter) {
                let parts = said_parts(tree, slot.arguments, &card.said);
                self.said_boxes = said_boxes(tree, &parts, card.said.len());
                // Reduced, it is white, and each step lights up and goes
                // back to white.
                self.step_colours.carried = Some(vec![Rgb::WHITE; parts.len()]);
                self.said = Some(parts);
            }
        }
        // A card's term that has become a display unfolds into its screen,
        // its unlit pixels left out.
        if let (Some(Outcome { unfolds: Some(_), .. }), Some(ribbon), None, Some(steps)) = (
            layer.card.as_ref().and_then(|card| card.result.as_ref()),
            slot.screen,
            &self.lit,
            self.steps,
        ) && state >= slot.base + steps
        {
            let term = slot.reduction.state(state);
            self.lit = lit_pixels(slot.reduction.store(), term, ribbon);
        }
        // A card's term that has become an interleaved display is counted
        // in blocks, to be averaged.
        if let (Some(_), Some(layout), None, Some(steps)) =
            (layer.average, slot.interleaved, &self.averaged, self.steps)
            && state >= slot.base + steps
            && pass == Pass::Draw
        {
            let term = slot.reduction.state(state);
            let blocks =
                Blocks::of(layouter, slot.reduction.store(), term, layout).map_err(|error| {
                    FilmError::Frame { layer: layer.name.clone(), error: Box::new(error) }
                })?;
            self.averaged = Some(blocks);
        }
        let carrying = self.step_colours.carried.is_some();
        let watchable = watchable || (carrying && !standing);
        let motion = match layer.style {
            StepStyle::Move(motion) if watchable || standing => Some(motion),
            StepStyle::Move(_) | StepStyle::Fade => None,
        };
        // A layer counted counts as its motion would without making it.
        if pass == Pass::Count {
            let moves = match (motion, &slot.reduction) {
                (Some(_), Reduction::Stepped(stepped)) => {
                    let colours = &self.step_colours;
                    slot.motions
                        .moves(stepped, (state, watchable), colours, layouter)
                        .map_err(|error| FilmError::Motion { layer: layer.name.clone(), error })?
                }
                _ => false,
            };
            let counted = match motion {
                Some(motion) if moves => {
                    let landed =
                        watchable && f64::from(moment.within) >= Timing::new(motion).landing();
                    moment.state + u64::from(landed)
                }
                _ => moment.counted(),
            };
            if appeared {
                slot.shown = slot.shown.max(slot.base + counted);
            }
            return Ok(());
        }
        let mut moved = None;
        // The box of a card's term once its reduction has finished.
        let mut finished = None;
        if let (Some(motion), Reduction::Stepped(stepped)) = (motion, &slot.reduction) {
            let shown = slot.motions.tween(
                stepped,
                (self.index, state, watchable),
                &self.step_colours,
                layouter,
            );
            match shown {
                Ok(tween) => {
                    let timing = Timing::new(motion);
                    let within = if watchable { f64::from(moment.within) } else { 0.0 };
                    let mut wanted = mark
                        .and_then(|mark| tween.bounds_of(parts_of(&self.marks[mark].0)))
                        .unwrap_or_else(|| tween.bounds_at(within, &timing));
                    self.inks.clear();
                    // A card's camera, like a close-up's, looks at the
                    // step's two diagrams as its lines go from one to the
                    // other, so that it settles on the last state as the
                    // last step lands, and holds still; it looks at the
                    // lines on every frame, drawn or not, where a display
                    // unfolds from them, so that it follows the same way
                    // however the film is cut into parts.
                    if draw || layer.card.is_some() {
                        tween.inks(within, &timing, &mut self.inks);
                    }
                    // A card's first state is drawn in the colours of the
                    // words of its parts until it turns white, and its last
                    // turns to the colour of its result.
                    if let Some(card) = &layer.card {
                        let tempo = film.tempo;
                        if let (Some(parts), Some(beats), false) =
                            (&self.said, card.example, watchable)
                            && state == slot.base
                            && local.get() < beats.whitens.get() + tempo.long.get()
                        {
                            for (ink, part) in self.inks.iter_mut().zip(parts) {
                                ink.colour = part_colour(card, *part, local, tempo);
                            }
                        }
                        let last = self.steps.is_some_and(|steps| state >= slot.base + steps);
                        if let (Some(result), true) = (&card.result, last) {
                            let turned =
                                progress(local, result.turns, tempo.long, tempo.easing) as f32;
                            for ink in &mut self.inks {
                                ink.colour = ink.colour.blended(result.colour, turned);
                            }
                            if let (Some(unfolds), Some(ribbon), Some(lit)) =
                                (result.unfolds, slot.screen, &self.lit)
                            {
                                let amount = progress(local, unfolds, tempo.long, tempo.easing);
                                if amount > 0.0 {
                                    let folded = std::mem::take(&mut self.inks);
                                    let cells =
                                        unfold(&folded, (ribbon, lit), amount, &mut self.inks);
                                    // The camera goes from the whole
                                    // diagram to the screen.
                                    wanted = wanted.mixed(cells, amount);
                                }
                            }
                            finished = Some(wanted);
                        }
                    }
                    let landed = watchable && within >= timing.landing();
                    moved = Some((wanted, landed));
                }
                Err(Unmoving::TooLarge) => {}
                Err(Unmoving::Failed(error)) => {
                    return Err(FilmError::Motion { layer: layer.name.clone(), error });
                }
            }
        }
        let counted = match moved {
            Some((_, landed)) => moment.state + u64::from(landed),
            None => moment.counted(),
        };
        if appeared {
            slot.shown = slot.shown.max(slot.base + counted);
        }

        // The camera.
        let (wanted, drawing) = match moved {
            Some((wanted, _)) => (wanted, Drawing::Moving),
            None if matches!(slot.reduction, Reduction::Page(_)) => {
                let Reduction::Page(page) = &slot.reduction else { unreachable!("matched") };
                let (right, bottom) = page.current().1.size();
                let whole = PictureBox { left: 0.0, top: 0.0, right, bottom };
                (whole, Drawing::Screen)
            }
            None => {
                // A run's term is never small enough to draw whole.
                let current = if matches!(slot.reduction, Reduction::Run(_)) {
                    None
                } else {
                    self.picture(slot, state, layouter)
                };
                let next = if moment.towards_next > 0.0 {
                    self.picture(slot, state + 1, layouter)
                } else {
                    None
                };
                match current {
                    Some(current) => {
                        let mut wanted = Self::target(&slot.pictures[current].2, mark);
                        if let Some(next) = next {
                            wanted = wanted.union(Self::target(&slot.pictures[next].2, mark));
                        }
                        (wanted, Drawing::Pictures { current, next })
                    }
                    None => {
                        // Too large to draw whole: drawn through a frame, the
                        // state a mix would show most of.
                        let shown = state + u64::from(moment.towards_next >= 0.5);
                        let term = slot.reduction.state(shown);
                        let extent = layouter.extent(slot.reduction.store(), term);
                        let own = (extent.width as f64, extent.height as f64);
                        // A camera that settles fits, on each axis, the
                        // largest of the sizes of the frames around, read
                        // every tenth of a second of the layer's time,
                        // each blended towards this frame's as it is
                        // further away.
                        let (right, bottom) = if slot.sampler.is_some() {
                            let window = film.rate.frames_in(layer.settle);
                            let stride = film.rate.frames_in(SETTLE_STRIDE).max(1);
                            slot.sizes.insert(shown, own);
                            let schedule = self.schedule.as_ref().expect("made above");
                            let mut around = Vec::new();
                            for sample in samples_around(frame, window, stride) {
                                let at = slot.base + schedule.at(sample).counted();
                                let size = slot.sampled_size(at, layouter).map_err(failed)?;
                                around.push((sample.abs_diff(frame), size));
                            }
                            settled(own, &around, window)
                        } else {
                            own
                        };
                        let whole = PictureBox { left: 0.0, top: 0.0, right, bottom };
                        // A run marks the arguments of the application it
                        // reduces, and a camera on them looks at them all.
                        framed_marks.clear();
                        let current = self
                            .marks
                            .iter()
                            .position(|(rule, _)| matches!(rule, MarkRule::Current));
                        let mut wanted = whole;
                        whole_box = Some(whole);
                        self.regions.clear();
                        self.region_names.clear();
                        self.region_parts.clear();
                        if let (false, Reduction::Run(run)) =
                            (layer.regions.is_empty(), &mut slot.reduction)
                        {
                            let found = run.regions().map_err(failed)?;
                            // The regions' colours turn to the plain colour
                            // when the layer says, and are then not drawn.
                            let plain = layer.tint.unwrap_or(film.plain);
                            let whitened = layer.whitens.map_or(0.0, |at| {
                                progress(local, at, film.tempo.long, film.tempo.easing)
                            });
                            // A region is known by its place among the run's
                            // regions, which no state of the run changes.
                            let coloured: Vec<(RunRegion, TermId, Rgb, usize)> = found
                                .into_iter()
                                .enumerate()
                                .filter_map(|(place, (region, part))| {
                                    let (_, colour) =
                                        layer.regions.iter().find(|(named, _)| *named == region)?;
                                    let colour = colour.blended(plain, whitened as f32);
                                    Some((region, part, colour, place))
                                })
                                .collect();
                            let parts: Vec<TermId> =
                                coloured.iter().map(|&(_, part, _, _)| part).collect();
                            if whitened < 1.0 {
                                for &(_, part, colour, _) in &coloured {
                                    if self.region_parts.iter().all(|&(known, _)| known != part) {
                                        self.region_parts.push((part, colour));
                                    }
                                }
                            }
                            // A part shared between places, such as a matrix
                            // of the model and its copy in the step that uses
                            // it, is coloured, and framed, at each.
                            let options = LocateOptions { occurrences: REGION_OCCURRENCES };
                            let placements =
                                layouter.locate_with(run.store(), term, &parts, options);
                            for (placed, (region, _, _, place)) in
                                placements.into_iter().zip(coloured)
                            {
                                for placed in placed {
                                    self.region_names.push((region, place));
                                    self.regions.push(PictureBox {
                                        left: placed.left as f64,
                                        top: placed.top as f64,
                                        right: (placed.left + placed.size.width) as f64,
                                        bottom: (placed.top + placed.size.height) as f64,
                                    });
                                }
                            }
                        }
                        // A camera on the regions looks at the band of them
                        // that holds the most.
                        if let CameraTarget::Regions(named) = &key.target {
                            if self.held.0 != Some(key_index) {
                                self.held = (Some(key_index), None);
                            }
                            let framed: Vec<PictureBox> = self
                                .regions
                                .iter()
                                .zip(&self.region_names)
                                .filter(|(_, (name, _))| named.is_empty() || named.contains(name))
                                .map(|(&area, _)| area)
                                .collect();
                            if let Some(band) = widest_band(&framed, self.held.1) {
                                wanted = band;
                                self.held.1 = Some((band.top + band.bottom) / 2.0);
                            }
                        }
                        // A camera on the display looks at its grid, where
                        // the term holds it whole; found too while a camera
                        // glides from it.
                        let on_display = |key: &CameraKey| key.target == CameraTarget::Display;
                        let needed = layer.cameras[chain..=key_index].iter().any(on_display);
                        if let (true, Reduction::Run(run)) = (needed, &mut slot.reduction) {
                            let display = run.display().map_err(failed)?;
                            let layout = run.run().layout();
                            let placed = layouter.locate(run.store(), term, &[display]);
                            if let Some(placed) = placed.into_iter().flatten().next() {
                                let origin = layout.display_origin();
                                let grid = layout.display_dimensions();
                                let left = placed.left as f64 + f64::from(origin.column.get());
                                let top = placed.top as f64 + f64::from(origin.row.get());
                                self.display = Some(PictureBox {
                                    left,
                                    top,
                                    right: left + f64::from(grid.width.get()),
                                    bottom: top + f64::from(grid.height.get()),
                                });
                            }
                        }
                        if let (CameraTarget::Display, Some(display)) = (&key.target, self.display)
                        {
                            wanted = display;
                        }
                        if let (Some(mark), Reduction::Run(run)) = (current, &mut slot.reduction) {
                            let arguments = run.current_arguments().map_err(failed)?;
                            let colour = self.colours[mark];
                            framed_marks
                                .extend(arguments.iter().take(8).map(|&term| (term, colour)));
                            if mark_target == Some(mark) {
                                let placements = layouter.locate(run.store(), term, &arguments);
                                let found =
                                    placements.into_iter().flatten().map(|placed| PictureBox {
                                        left: placed.left as f64,
                                        top: placed.top as f64,
                                        right: (placed.left + placed.size.width) as f64,
                                        bottom: (placed.top + placed.size.height) as f64,
                                    });
                                if let Some(union) = found.reduce(PictureBox::union) {
                                    wanted = union;
                                }
                            }
                        }
                        (wanted, Drawing::Framed { term })
                    }
                }
            }
        };
        // The picture keeps clear of the captions.
        let free = Self::free_of_captions(layer, rectangle, text.height(film.text_scale), widest);
        // A card's term is drawn on every frame in the middle of its room,
        // the free part of the card less half the margin of its camera, as
        // that margin moves from key to key, as large as fits at one scale
        // across and down, but stretched across to an eighth of the room's
        // width and down to a quarter of its height if it is less.
        let view = if layer.card.is_some() {
            let margin = match key_index.checked_sub(1) {
                Some(before) => {
                    let amount = progress(local, key.at, key.over, key.easing);
                    layer.cameras[before].margin
                        + (key.margin - layer.cameras[before].margin) * amount
                }
                None => key.margin,
            } / 2.0;
            let room = ScreenRect {
                left: free.left + free.width * margin,
                top: free.top + free.height * margin,
                width: free.width * (1.0 - 2.0 * margin),
                height: free.height * (1.0 - 2.0 * margin),
            };
            let wanted = key.area.map_or(wanted, |area| wanted.part(area));
            centred(wanted, (room, rectangle), LARGEST_PIXEL).0
        } else if layer.follow.get() <= 0.0 {
            // A camera that does not follow shows the fit of its key on
            // every frame; while a key takes over, it glides to it from the
            // view of the key before on the same frame, that key's fit or,
            // if it is still taking over, its own glide, so that a move
            // that starts before the one before has ended goes on from it
            // without stopping; each scale by a constant ratio, the smaller
            // of the two targets on a straight path across the screen.
            let target_of = |index: usize| -> Option<PictureBox> {
                let other = &layer.cameras[index];
                let target = if other.target == key.target {
                    Some(wanted)
                } else {
                    match other.target {
                        CameraTarget::Whole => whole_box,
                        CameraTarget::Display => self.display,
                        CameraTarget::Regions(_) | CameraTarget::Mark(_) => None,
                    }
                }?;
                Some(other.area.map_or(target, |area| target.part(area)))
            };
            let area = |area: PictureBox| (area.right - area.left) * (area.bottom - area.top);
            let mut shown: Option<(PictureBox, View)> = None;
            for index in chain..=key_index {
                let other = &layer.cameras[index];
                let Some(target) = target_of(index) else {
                    shown = None;
                    continue;
                };
                let to = fit(target, free, other.fit, other.margin).extended(free, rectangle);
                shown = Some(match shown {
                    Some((before, from)) if moving(index) => {
                        // The part of it its view shows: all of it, unless
                        // the view shows it at its actual size.
                        let focus = if area(target) <= area(before) {
                            in_view(target, to)
                        } else {
                            in_view(before, from)
                        };
                        let focus =
                            ((focus.left + focus.right) / 2.0, (focus.top + focus.bottom) / 2.0);
                        let amount = progress(local, other.at, other.over, other.easing);
                        (target, glide(from, to, focus, amount))
                    }
                    _ => (target, to),
                });
            }
            let wanted = key.area.map_or(wanted, |area| wanted.part(area));
            shown.map_or_else(
                || fit(wanted, free, key.fit, key.margin).extended(free, rectangle),
                |(_, view)| view,
            )
        } else {
            let wanted = key.area.map_or(wanted, |area| wanted.part(area));
            let target = fit(wanted, free, key.fit, key.margin).extended(free, rectangle);
            match self.view {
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
        let mapping = Mapping { left: view.left, top: view.top, across, down };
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
        let plain = layer.tint.unwrap_or(film.plain);
        // A card's term rises from the words of its example, part by part,
        // and is put together as they gather; one whose parts are not known
        // fades in as they gather.
        let mut shown = 1.0;
        let size = (f64::from(width), f64::from(height));
        let (risen, words) = match (&layer.card, &self.said) {
            (Some(card), Some(_)) => (
                risen_boxes((card, widest), size, &self.said_boxes, mapping),
                word_boxes((card, widest), size),
            ),
            _ => (Vec::new(), Vec::new()),
        };
        let drawing = match (&layer.card, &self.said) {
            (Some(card), said) if card.example.is_some() => {
                let beats = card.example.expect("matched");
                let gathered = progress(local, beats.gathers, film.tempo.long, film.tempo.easing);
                match said {
                    _ if local < beats.rises => None,
                    // Until the first state has turned white, a part's
                    // piece is drawn apart from the white base under it.
                    Some(parts)
                        if state == slot.base && local < beats.whitens.plus(film.tempo.long) =>
                    {
                        let said = (self.inks.as_slice(), parts.as_slice(), &*self.said_boxes);
                        let timing = (beats, film.tempo);
                        draw_parts(timing, said, (mapping, &risen, &words), local, accumulator);
                        None
                    }
                    Some(_) => Some(drawing),
                    None => {
                        shown = gathered as f32;
                        Some(drawing)
                    }
                }
            }
            _ => Some(drawing),
        };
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
                let store = slot.reduction.store();
                let shape = ((width, height), (across, down));
                // The arguments marked, and the regions, each counted
                // where it lights the picture.
                let marks: Vec<(TermId, Rgb)> =
                    framed_marks.iter().chain(&self.region_parts).copied().collect();
                let colouring = Colouring { plain, marks: &marks };
                draw_framed(
                    layouter,
                    (store, term),
                    view,
                    shape,
                    &colouring,
                    layer.tone,
                    accumulator,
                )
                .map_err(|error| FilmError::Frame {
                    layer: layer.name.clone(),
                    error: Box::new(error),
                })?;
            }
            Some(Drawing::Screen) => {
                let Reduction::Page(page) = &mut slot.reduction else {
                    unreachable!("a screen is a page's")
                };
                // Each piece of text the page writes is lit in the colour of
                // the new, which fades to the layer's: the page that wrote
                // each pixel, and the colour of each page.
                let lighting = match (layer.newest, self.schedule.as_ref()) {
                    (Some(newest), Some(schedule)) => {
                        let base = slot.base;
                        let shown = |frame| page.page_at(base + schedule.at(frame).counted());
                        let tempo = (film.rate, film.tempo.easing);
                        let colours = page_colours(shown, frame, (newest, plain), tempo);
                        Some((page.writers().map_err(failed)?.to_vec(), colours))
                    }
                    (None, _) | (_, None) => None,
                };
                // The display's diagram in blocks, the grid's and those
                // around it, first as the share of each its lines light,
                // then as bright as its calibration shows them, perhaps
                // turned to a colour.
                let stretched = layer.stretch.map_or(1.0, |stretch| {
                    progress(local, stretch.at, stretch.over, stretch.easing)
                });
                let contrasted = contrasted(layer, local);
                let turned = layer.turn.map_or(0.0, |turn| {
                    let to = progress(local, turn.at, turn.over, turn.easing);
                    let back =
                        turn.back.map_or(0.0, |(at, over)| progress(local, at, over, turn.easing));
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
                diagram = Some(diagram_box(blocks, (mapping, (0.0, 0.0))));
            }
            Some(Drawing::Pictures { current, next }) => {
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
            }
        }
        // The display a card's term has become gives way to its blocks,
        // its lines fading as they come in, each as bright as the share of
        // it its lines light, and then stretched to the display's
        // calibration, but for those above its grid and right of it, which
        // are black, so that only its pixels and the band beneath them
        // show, and no line beside them; as it turns to the colour of its
        // result, the band fades to black too, leaving the grid's blocks
        // alone, its pixels as square tiles.
        if let (Some(blocks), Some(average), Some(layout), Some(steps)) =
            (&self.averaged, layer.average, slot.interleaved, self.steps)
            && state >= slot.base + steps
        {
            let averaged = progress(local, average.at, average.over, average.easing) as f32;
            let stretched = layer
                .stretch
                .map_or(1.0, |stretch| progress(local, stretch.at, stretch.over, stretch.easing));
            let contrasted = contrasted(layer, local);
            let tempo = film.tempo;
            let result = layer.card.as_ref().and_then(|card| card.result.as_ref());
            let (hue, turned) = result.map_or((plain, 0.0), |result| {
                let turned = progress(local, result.turns, tempo.long, tempo.easing) as f32;
                (plain.blended(result.colour, turned), turned)
            });
            let around = hue.scaled(1.0 - turned);
            let hue = |place: BlockPlace| match place {
                BlockPlace::Grid(_) => hue,
                BlockPlace::Below => around,
                BlockPlace::Around => Rgb::BLACK,
            };
            let origin = layout.display_origin();
            let origin = (f64::from(origin.column.get()), f64::from(origin.row.get()));
            let levels = (stretched, contrasted, averaged);
            accumulator.fade(averaged);
            lay_blocks(blocks, (mapping, origin), levels, hue, accumulator);
        }
        let opacity = presence(
            real,
            (layer.appearance.enter, layer.appearance.leave),
            layer.appearance.fade,
            film.tempo.easing,
        ) * flown.map_or(1.0, landed);
        // A card that flies onto a region of a run turns to the region's
        // colour before it takes off, and carries it there.
        let coded = layer
            .fly
            .and_then(|flight| {
                let regions = &storyboard.layers[flight.to.0].regions;
                let colour = regions.iter().find(|(region, _)| *region == flight.region)?.1;
                let lead = film.tempo.long.get() + CODING_LEAD.get();
                let starts = Seconds::new((flight.at.get() - lead).max(0.0))?;
                let amount = progress(real, starts, film.tempo.long, film.tempo.easing) as f32;
                Some((colour, amount))
            })
            .unwrap_or((film.plain, 0.0));
        accumulator.tint(coded.0, coded.1);
        let corner = (rectangle.left.round() as i64, rectangle.top.round() as i64);
        // A layer that does not fill the screen, or is given a border of
        // its own, stands on the background, in its frame or, until it
        // moves, under its display alone.
        if layer.place != Place::Full || layer.border.is_some() {
            let moved = layer
                .moves
                .first()
                .map_or(0.0, |first| progress(real, first.at, first.over, film.tempo.easing));
            let (ground, bordered) = ground_pixels(layer.ground, diagram, (width, height), moved);
            let strength = shown * inside;
            canvas.underlay(accumulator, (corner, ground), film.background, (opacity, strength));
            // A thin frame around it, its four sides apart so that what is
            // behind shows through a layer that is fading in.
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
                let (frame, strength) =
                    layer.border.map_or((film.plain, 0.6), |border| (border, 1.0));
                let frame = frame.blended(coded.0, coded.1);
                canvas.blend_rectangle(from, to, frame, strength * bordered as f32 * opacity);
            }
        }
        // A card's term is drawn over its texts, but for the result, which
        // moves over it: what moves goes over what stands still, and no text
        // covers a term.
        let finished = finished.map(|whole: PictureBox| {
            let (left, top) = (
                (whole.left - mapping.left) * mapping.across,
                (whole.top - mapping.top) * mapping.down,
            );
            PictureBox {
                left,
                top,
                right: left + (whole.right - whole.left) * mapping.across,
                bottom: top + (whole.bottom - whole.top) * mapping.down,
            }
        });
        let counts = self.steps.map(|most| {
            let steps = counted.max(reached).min(most);
            Counts { steps, bits: slot.bits_of(slot.base + steps) }
        });
        let card_rectangle =
            ScreenRect { width: f64::from(width), height: f64::from(height), ..rectangle };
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
                widest,
                tint: coded,
                plain: film.plain,
            };
            write_texts(card, local, Lettering::Under, writing);
        }
        canvas.compose(accumulator, corner, opacity * shown * inside);

        // The captions not on a region, each where it says; those on a
        // region wait for the director, which places them clear of the
        // counter and of one another.
        for (index, caption) in layer.captions.iter().enumerate() {
            let fade = Seconds::new(0.35).expect("a time");
            let leave = Seconds::new((caption.to.get() - fade.get()).max(caption.from.get()));
            let amount = presence(real, (caption.from, leave), fade, film.tempo.easing) * opacity;
            if amount <= 0.0 {
                continue;
            }
            let scale = film.text_scale;
            let text_width = text.width(&caption.text, scale);
            let (left, top) = if let Some(region) = caption.on {
                let seen = self.seen_regions.iter().find(|&&(name, _, _)| name == region);
                let Some(&(_, seen, true)) = seen else {
                    continue;
                };
                let piece = PictureBox {
                    left: seen.left - rectangle.left,
                    top: seen.top - rectangle.top,
                    right: seen.left - rectangle.left + seen.width,
                    bottom: seen.top - rectangle.top + seen.height,
                };
                let gap = i64::from(scale) * 3;
                let left = ((piece.left + piece.right) / 2.0).round() as i64 - text_width / 2;
                let most = (i64::from(width) - text_width - gap).max(gap);
                let lowest = (i64::from(height) - text.height(scale) - gap).max(gap);
                let top = (piece.top.round() as i64 + gap).clamp(gap, lowest);
                let place = (corner.0 + left.clamp(gap, most), corner.1 + top);
                let size = (text_width, text.height(scale) + i64::from(scale));
                captions.push(PendingCaption {
                    layer: self.index,
                    caption: index,
                    place,
                    size,
                    gap,
                    lowest: corner.1 + lowest,
                    amount,
                });
                continue;
            } else {
                let left = corner.0 + (i64::from(width) - text_width) / 2;
                let gap = i64::from(height) / 18;
                let top = match caption.position {
                    CaptionPosition::Top => corner.1 + gap,
                    CaptionPosition::Bottom => {
                        corner.1 + i64::from(height) - gap - text.height(scale)
                    }
                };
                (left, top)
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
                widest,
                tint: coded,
                plain: film.plain,
            };
            write_texts(card, local, Lettering::Over, writing);
        }
        Ok(())
    }
}

/// The top at which a caption `size` wide and high, its left at `left`,
/// stands clear of every caption `written` before it, each a rectangle from
/// its top left to its bottom right, by `gap`: from `top` down, below each
/// it would meet, but no lower than `lowest`.
fn stacked(
    written: &[(i64, i64, i64, i64)],
    (left, top): (i64, i64),
    (width, height): (i64, i64),
    gap: i64,
    lowest: i64,
) -> i64 {
    let mut top = top;
    loop {
        let met = written
            .iter()
            .filter(|&&(near, high, far, low)| {
                near < left + width + gap
                    && left < far + gap
                    && high < top + height + gap
                    && top < low + gap
            })
            .map(|&(.., low)| low + gap)
            .max();
        match met {
            Some(below) if below <= lowest => top = below,
            Some(_) | None => return top,
        }
    }
}

/// How long before it takes off a flying layer has turned to the colour
/// of the region it flies onto.
const CODING_LEAD: Seconds = Seconds::milliseconds(200);

/// The rectangle `amount` of the way, from 0 to 1, from `from` to `to`:
/// its middle on the straight line between theirs, its sides changing by
/// a constant ratio, so that it shrinks as fast at the end as at the start.
fn flown_to(from: ScreenRect, to: ScreenRect, amount: f64) -> ScreenRect {
    let side = |from: f64, to: f64| from.max(1.0) * (to.max(1.0) / from.max(1.0)).powf(amount);
    let (width, height) = (side(from.width, to.width), side(from.height, to.height));
    let middle = |start: f64, length: f64, to_start: f64, to_length: f64| {
        let (from, to) = (start + length / 2.0, to_start + to_length / 2.0);
        from + (to - from) * amount
    };
    ScreenRect {
        left: middle(from.left, from.width, to.left, to.width) - width / 2.0,
        top: middle(from.top, from.height, to.top, to.height) - height / 2.0,
        width,
        height,
    }
}

/// How much of a flying layer shows `amount` of the way through its
/// flight: all of it until the last quarter, in which it fades as it
/// lands, on a smootherstep.
fn landed(amount: f64) -> f32 {
    let left = ((1.0 - amount) / 0.25).clamp(0.0, 1.0);
    Easing::Smoother.apply(left) as f32
}

/// Of `pieces`, boxes in the picture, the widest in the picture, seen
/// on a layer of `size` pixels through `mapping`, in the layer's pixels:
/// the part of it on the layer, or if none is, the edge or corner of the
/// layer nearest it; and whether it is in view. Widest in the picture, not
/// on the layer, so that whatever flies to it while the camera moves keeps
/// to one piece; and every side kept to the layer, not cut off, so that
/// where it is seen moves as the camera does, from the edge it comes in
/// at onto it. None if there are no pieces.
fn widest_on_layer(
    pieces: impl Iterator<Item = PictureBox>,
    mapping: Mapping,
    (width, height): (u32, u32),
) -> Option<(PictureBox, bool)> {
    let (width, height) = (f64::from(width), f64::from(height));
    let piece = pieces.max_by(|first, second| {
        (first.right - first.left).total_cmp(&(second.right - second.left))
    })?;
    let seen = PictureBox {
        left: ((piece.left - mapping.left) * mapping.across).clamp(0.0, width),
        top: ((piece.top - mapping.top) * mapping.down).clamp(0.0, height),
        right: ((piece.right - mapping.left) * mapping.across).clamp(0.0, width),
        bottom: ((piece.bottom - mapping.top) * mapping.down).clamp(0.0, height),
    };
    Some((seen, seen.right > seen.left && seen.bottom > seen.top))
}

/// The band of `regions` a camera on them frames. The regions, each
/// counted only to four times the height most of them have, so that one
/// deep region neither flattens the rest nor bridges two bands, are grouped
/// by their rows, a region joining the band above it if it starts less than
/// that band's height below it. Of the bands that hold at least a quarter
/// of the width the widest holds, the one whose middle row is nearest
/// `held`, the middle of the band framed last, is framed, so that the
/// camera stays on one band while parts move between bands; with nothing
/// held, the widest.
fn widest_band(regions: &[PictureBox], held: Option<f64>) -> Option<PictureBox> {
    let mut heights: Vec<f64> = regions.iter().map(|area| area.bottom - area.top).collect();
    heights.sort_by(f64::total_cmp);
    let most = 4.0 * heights.get(heights.len() / 2)?;
    let mut areas: Vec<PictureBox> = regions
        .iter()
        .map(|&area| PictureBox { bottom: area.bottom.min(area.top + most), ..area })
        .collect();
    areas.sort_by(|first, second| first.top.total_cmp(&second.top));
    // Each band: the box around it and the width it holds.
    let mut bands: Vec<(PictureBox, f64)> = Vec::new();
    for area in areas {
        let width = area.right - area.left;
        match bands.last_mut() {
            Some((band, holds)) if area.top < band.bottom + (band.bottom - band.top) => {
                *band = band.union(area);
                *holds += width;
            }
            _ => bands.push((area, width)),
        }
    }
    let widest = bands.iter().map(|&(_, holds)| holds).fold(0.0, f64::max);
    let chosen = match held {
        Some(middle) => bands.iter().filter(|&&(_, holds)| 4.0 * holds >= widest).min_by(
            |(first, _), (second, _)| {
                let distance = |band: &PictureBox| ((band.top + band.bottom) / 2.0 - middle).abs();
                distance(first).total_cmp(&distance(second))
            },
        ),
        None => bands.iter().max_by(|first, second| first.1.total_cmp(&second.1)),
    };
    chosen.map(|&(band, _)| band)
}

/// The part of `area` that `view` shows, or all of it if the view shows
/// none of it.
fn in_view(area: PictureBox, view: View) -> PictureBox {
    let shown = PictureBox {
        left: area.left.max(view.left),
        top: area.top.max(view.top),
        right: area.right.min(view.left + view.width),
        bottom: area.bottom.min(view.top + view.height),
    };
    if shown.left < shown.right && shown.top < shown.bottom { shown } else { area }
}

/// The colour of every page up to the one shown at frame `frame`, `shown`
/// giving the page shown at each frame of the layer: a page first shown
/// less than `newest.fades` before is in `newest.colour` fading to `plain`
/// on `easing`, and every other in `plain`. A page shown when the layer
/// appeared, at its frame 0, is not new.
fn page_colours(
    shown: impl Fn(u32) -> PageNumber,
    frame: u32,
    (newest, plain): (Newest, Rgb),
    (rate, easing): (FrameRate, Easing),
) -> Vec<Rgb> {
    let now = shown(frame).index();
    let mut colours = vec![plain; now + 1];
    // Walking back a frame at a time, the pages shown now that were not
    // shown a frame before were first shown as many frames ago as walked.
    let mut coloured = now + 1;
    for back in 0..rate.frames_in(newest.fades) {
        let Some(before) = frame.checked_sub(back + 1) else { break };
        let earlier = shown(before).index();
        if earlier + 1 < coloured {
            let age =
                Seconds::new(f64::from(back) / f64::from(rate.get())).unwrap_or(Seconds::ZERO);
            let faded = progress(age, Seconds::ZERO, newest.fades, easing) as f32;
            for colour in &mut colours[earlier + 1..coloured] {
                *colour = newest.colour.blended(plain, faded);
            }
            coloured = earlier + 1;
        }
        if coloured <= 1 {
            break;
        }
    }
    colours
}

/// Which pixels are lit, row after row, of the display `term` is, drawn as
/// `ribbon` says with pixels lit or not; `None` if it is not one.
fn lit_pixels(store: &TermStore, term: TermId, ribbon: Ribbon) -> Option<Vec<bool>> {
    let canvas = Display::decode(store, term).ok()?;
    if canvas.shape() != ribbon.shape || canvas.size() != ribbon.size {
        return None;
    }
    let off = Binary::new(ribbon.size).off();
    Some(canvas.shades().iter().map(|&shade| shade != off).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::director::Director;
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
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("storyboards/stories.film");
        let hidden = crate::storyboard::read(&std::fs::read_to_string(path).unwrap()).unwrap();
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

    #[test]
    fn a_settling_camera_reads_every_stride_th_frame_within_its_window() {
        let around =
            |frame, window, stride| -> Vec<u32> { samples_around(frame, window, stride).collect() };
        assert_eq!(around(20, 9, 6), [12, 18, 24]);
        assert_eq!(around(18, 6, 6), [12, 24]);
        assert_eq!(around(3, 9, 6), [0, 6, 12]);
        assert_eq!(around(4, 2, 1), [2, 3, 5, 6]);
        assert!(around(4, 0, 1).is_empty());
        // The next frame reads at most one frame the last did not.
        for frame in 0..200 {
            let (now, next) = (around(frame, 54, 6), around(frame + 1, 54, 6));
            assert!(next.iter().filter(|sample| !now.contains(sample)).count() <= 1);
        }
    }

    #[test]
    fn a_caption_on_a_region_stands_below_those_it_would_cover() {
        // Captions 100 wide and 20 high, 6 apart, under none lower than 200.
        let size = (100, 20);
        assert_eq!(stacked(&[], (50, 10), size, 6, 200), 10);
        // Below one in its way, and below the next that is then in its way.
        let written = [(0, 10, 100, 30), (120, 36, 220, 56)];
        assert_eq!(stacked(&written, (60, 10), size, 6, 200), 62);
        // Clear of them across, or by more than the gap, it stays.
        assert_eq!(stacked(&written, (230, 10), size, 6, 200), 10);
        assert_eq!(stacked(&written[..1], (60, 60), size, 6, 200), 60);
        // Never below the lowest it may stand at.
        assert_eq!(stacked(&written, (60, 10), size, 6, 50), 36);
    }

    /// Whether two rectangles, each from its top left to its bottom right,
    /// share a pixel.
    fn meet(one: (i64, i64, i64, i64), other: (i64, i64, i64, i64)) -> bool {
        one.0 < other.2 && other.0 < one.2 && one.1 < other.3 && other.1 < one.3
    }

    #[test]
    fn a_caption_that_would_cover_the_counter_goes_straight_below_it() {
        let caption = |left: i64, top: i64| PendingCaption {
            layer: 0,
            caption: 0,
            place: (left, top),
            size: (100, 20),
            gap: 6,
            lowest: 1000,
            amount: 1.0,
        };
        // The counter's two lines in the top right of a frame 1920 wide.
        let counter = [(1500, 36, 1884, 68), (1400, 84, 1884, 116)];
        let captions = [caption(100, 40), caption(1600, 40), caption(1620, 50), caption(1600, 8)];
        let tops = caption_tops(&captions, &counter);
        // One clear of it stays; one on it goes below both its lines, at
        // its left, and the next below that one; one above it by the gap
        // stays.
        assert_eq!(tops, [40, 122, 148, 8]);
    }

    #[test]
    fn no_caption_on_a_region_covers_the_counter_or_another_caption() {
        // The run shot's captions at the film's scale, in every place across
        // the top of the frame and every order, under a counter in the top
        // right as wide as any count of steps and bits it shows.
        let text = TextWriter::unscii_8();
        let (width, height, scale) = (1920i64, 1080i64, 2u32);
        let counter_scale = 4;
        let margin = height / 30;
        let words = ["embedding", "attention", "MLP", "classifier"];
        let gap = i64::from(scale) * 3;
        let line = text.height(counter_scale);
        let mut seed: u64 = 0x2545_f491_4f6c_dd1d;
        let mut next = |below: i64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % below.unsigned_abs()) as i64
        };
        let mut checked = 0;
        for digits in 1..=12 {
            let steps = format!("{} β-reductions", "9".repeat(digits));
            let bits = format!("{} BLC bits", "9".repeat(digits + 2));
            let right = width - margin;
            let counter = [
                (right - text.width(&steps, counter_scale), margin, right, margin + line),
                (
                    right - text.width(&bits, counter_scale),
                    margin + line + line / 2,
                    right,
                    margin + 2 * line + line / 2,
                ),
            ];
            for _ in 0..500 {
                let captions: Vec<PendingCaption> = words
                    .iter()
                    .enumerate()
                    .map(|(index, word)| {
                        let size = (text.width(word, scale), text.height(scale) + i64::from(scale));
                        let left = gap + next(width - size.0 - 2 * gap);
                        let top = gap + next(height / 4);
                        PendingCaption {
                            layer: 0,
                            caption: index,
                            place: (left, top),
                            size,
                            gap,
                            lowest: height - text.height(scale) - gap,
                            amount: 1.0,
                        }
                    })
                    .collect();
                let tops = caption_tops(&captions, &counter);
                let boxes: Vec<(i64, i64, i64, i64)> = captions
                    .iter()
                    .zip(&tops)
                    .map(|(caption, &top)| {
                        let (left, (across, down)) = (caption.place.0, caption.size);
                        (left, top, left + across, top + down)
                    })
                    .collect();
                for (index, (caption, &placed)) in captions.iter().zip(&boxes).enumerate() {
                    assert!(counter.iter().all(|&line| !meet(placed, line)), "{placed:?}");
                    assert!(boxes[..index].iter().all(|&other| !meet(placed, other)));
                    // It moves only down, and only if something was in its way.
                    assert_eq!(placed.0, caption.place.0);
                    assert!(placed.1 >= caption.place.1);
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 6000);
    }

    #[test]
    fn a_page_is_lit_new_as_it_is_written_and_fades_over_its_time() {
        let rate = FrameRate::SIXTY;
        let green = Rgb::of_hue(crate::colour::Hue::new(120.0).unwrap());
        let newest = Newest { colour: green, fades: Seconds::new(1.0).unwrap() };
        // Page 1 is shown from the start, page 2 from frame 30, pages 3 and
        // 4 from frame 60 together, and nothing after.
        let shown = |frame: u32| {
            PageNumber(match frame {
                0..30 => 1,
                30..60 => 2,
                _ => 4,
            })
        };
        let colours =
            |frame| page_colours(shown, frame, (newest, Rgb::WHITE), (rate, Easing::Linear));
        // A page shown when the layer appears is not new.
        assert_eq!(colours(0), [Rgb::WHITE, Rgb::WHITE]);
        assert_eq!(colours(10), [Rgb::WHITE, Rgb::WHITE]);
        // A page is new as it is first shown, and fades as it gets older.
        assert_eq!(colours(30)[2], green.blended(Rgb::WHITE, 0.0));
        assert_eq!(colours(45)[2], green.blended(Rgb::WHITE, 0.25));
        // Pages shown at once fade at once, beside an older one fading.
        let both = colours(75);
        assert_eq!((both[3], both[4]), (green.blended(Rgb::WHITE, 0.25), both[3]));
        assert_eq!(both[2], green.blended(Rgb::WHITE, 0.75));
        // And once their time is over, they are the layer's.
        assert_eq!(colours(130), [Rgb::WHITE; 5]);
    }

    #[test]
    fn a_display_s_blocks_cover_whole_pixels_each_one_block_however_the_view_moves() {
        let side = 76.0;
        for (start, scale) in [(0.0, 1.0), (13.37, 110.0 / 76.0), (-4.2, 0.052_63), (91.5, 0.0731)]
        {
            for shift in [0.0, 0.31, 7.77] {
                let view = (start + shift, scale);
                let edges: Vec<f64> =
                    (0..40).map(|at| block_edge(f64::from(at) * side, view, true)).collect();
                // On whole pixels, one after another, with no gap and no
                // pixel shared: each block's right edge is the next one's
                // left, and a block is a pixel at least.
                assert!(edges.iter().all(|edge| edge.fract() == 0.0), "{view:?}");
                assert!(edges.windows(2).all(|two| two[1] - two[0] >= 1.0), "{view:?}");
                // No further than half a pixel from where the view puts it.
                for (at, edge) in edges.iter().enumerate() {
                    let exact = (at as f64 * side - view.0) * view.1;
                    assert!((edge - exact).abs() <= 0.5, "{view:?}");
                }
            }
        }
    }

    #[test]
    fn a_page_on_its_display_stands_on_it_alone_until_it_moves_and_then_on_its_frame() {
        let size = (200, 100);
        // The display's diagram reaches past the layer's left and below
        // it, and lies on pixels already, or does not.
        let display = Some(area(-40.0, 20.0, 150.0, 130.0));
        let pixels = |ground, display, moved| ground_pixels(ground, display, size, moved);
        let frame = PixelBox { near: (0, 0), far: (200, 100) };
        let within = |near, far| PixelBox { near, far };
        // In its frame, the border at full, whatever it shows and however
        // far it has moved; and so on its display when it shows none.
        for moved in [0.0, 0.5, 1.0] {
            assert_eq!(pixels(Ground::Frame, display, moved), (frame, 1.0));
            assert_eq!(pixels(Ground::Display, None, moved), (frame, 1.0));
        }
        // On its display: the box cut to the frame and no border before
        // the move, growing to the frame over it, the border with it, on
        // whole pixels.
        assert_eq!(pixels(Ground::Display, display, 0.0), (within((0, 20), (150, 100)), 0.0));
        assert_eq!(pixels(Ground::Display, display, 0.5), (within((0, 10), (175, 100)), 0.5));
        assert_eq!(pixels(Ground::Display, display, 1.0), (frame, 1.0));
        let between = Some(area(10.4, 10.6, 120.2, 60.5));
        assert_eq!(pixels(Ground::Display, between, 0.0), (within((10, 11), (120, 61)), 0.0));
    }

    #[test]
    fn a_display_s_diagram_box_is_where_its_outermost_blocks_lie() {
        use crate::source::BlockLevel;
        use lambda_library::components::display::grid::Shape;
        // A grid of three blocks by two, ten pixels a side, under a row of
        // blocks cut to the two pixels of its binder's line and over one
        // cut to seven, and a column right of it cut to five.
        let level = BlockLevel { lit: 50, area: 100, off: 40, on: 60 };
        let blocks = Blocks {
            shape: Shape { columns: 3, rows: 2 },
            side: 10,
            levels: vec![level; 6],
            whole: Shape { columns: 4, rows: 4 },
            above: 1,
            diagram: vec![level; 16],
            bounds: (0.0, -2.0, 35.0, 27.0),
        };
        for (mapping, origin) in [
            (Mapping { left: -3.3, top: -6.0, across: 1.7, down: 1.7 }, (0.0, 0.0)),
            (Mapping { left: 2.0, top: 1.0, across: 0.75, down: 0.75 }, (4.5, 3.25)),
        ] {
            let mut accumulator = Accumulator::new(100, 80);
            let levels = (1.0, 0.0, 1.0);
            lay_blocks(&blocks, (mapping, origin), levels, |_| Rgb::WHITE, &mut accumulator);
            let covered: Vec<(u32, u32)> = (0..80)
                .flat_map(|row| (0..100).map(move |column| (column, row)))
                .filter(|&(column, row)| accumulator.pixel(column, row).1 > 0.0)
                .collect();
            let least = |pick: fn(&(u32, u32)) -> u32| covered.iter().map(pick).min().unwrap();
            let most = |pick: fn(&(u32, u32)) -> u32| covered.iter().map(pick).max().unwrap();
            let laid = PictureBox {
                left: f64::from(least(|pixel| pixel.0)),
                top: f64::from(least(|pixel| pixel.1)),
                right: f64::from(most(|pixel| pixel.0) + 1),
                bottom: f64::from(most(|pixel| pixel.1) + 1),
            };
            assert_eq!(diagram_box(&blocks, (mapping, origin)), laid, "{mapping:?}");
            // Every pixel within it covered whole.
            assert!(covered.iter().all(|&(column, row)| accumulator.pixel(column, row).1 >= 1.0));
            let inside = (laid.right - laid.left) * (laid.bottom - laid.top);
            assert_eq!(covered.len() as f64, inside);
        }
    }

    #[test]
    fn a_layer_moves_from_its_place_to_the_next_and_stays() {
        let storyboard = crate::storyboard::read(
            "film 1920x1080 60fps\nshot a 10s\nlayer a/b\n    source term \"x\"\n    \
             place cell 1,1 of 1x2\n    move at 2s over 1s to cell 3,4 of 3x4\n",
        )
        .unwrap();
        let layer = &storyboard.layers[0];
        let at = |time: f64| LayerState::rectangle(layer, &storyboard, Seconds::new(time).unwrap());
        let (from, to) = (layer.place, layer.moves[0].to);
        let placed = |place| LayerState::placed(place, &storyboard, layer.shot);
        assert_eq!(at(0.0), placed(from));
        assert_eq!(at(2.0), placed(from));
        assert_eq!(at(3.0), placed(to));
        assert_eq!(at(9.0), placed(to));
        let half = at(2.5);
        let (start, end) = (at(2.0), at(3.0));
        assert!(half.width < start.width && half.width > end.width);
        assert!(half.left > start.left && half.left < end.left);
    }

    fn area(left: f64, top: f64, right: f64, bottom: f64) -> PictureBox {
        PictureBox { left, top, right, bottom }
    }

    #[test]
    fn a_camera_on_regions_frames_the_band_that_holds_most_of_them() {
        let regions = [
            area(0.0, 0.0, 10.0, 2.0),
            area(10.0, 0.0, 20.0, 3.0),
            area(0.0, 100.0, 100.0, 104.0),
            area(100.0, 102.0, 150.0, 110.0),
        ];
        // The band at the top holds 20 columns, the one below 150.
        assert_eq!(widest_band(&regions, None), Some(area(0.0, 100.0, 150.0, 110.0)));
        // A region starting within a band's height below it joins it.
        let near = [area(0.0, 0.0, 10.0, 4.0), area(10.0, 6.0, 20.0, 12.0)];
        assert_eq!(widest_band(&near, None), Some(area(0.0, 0.0, 20.0, 12.0)));
        // One deep region counts to four times the band's usual height.
        let deep =
            [area(0.0, 0.0, 10.0, 2.0), area(10.0, 0.0, 20.0, 2.0), area(20.0, 0.0, 30.0, 100.0)];
        assert_eq!(widest_band(&deep, None), Some(area(0.0, 0.0, 30.0, 8.0)));
        // Nor does it bridge two bands.
        let bridge =
            [area(0.0, 0.0, 10.0, 2.0), area(10.0, 0.0, 20.0, 100.0), area(0.0, 90.0, 30.0, 92.0)];
        assert_eq!(widest_band(&bridge, None), Some(area(0.0, 90.0, 30.0, 92.0)));
        assert_eq!(widest_band(&[], None), None);
    }

    #[test]
    fn a_camera_on_regions_keeps_the_band_nearest_its_last_while_it_holds_a_quarter() {
        // The band near the last holds 10 columns, the other 30: kept,
        // though it has moved.
        let kept = [area(0.0, 20.0, 10.0, 22.0), area(0.0, 90.0, 30.0, 92.0)];
        assert_eq!(widest_band(&kept, Some(1.0)), Some(area(0.0, 20.0, 10.0, 22.0)));
        // The band near the last holds 10 columns, the other 50: left.
        let left = [area(0.0, 0.0, 10.0, 2.0), area(0.0, 90.0, 50.0, 92.0)];
        assert_eq!(widest_band(&left, Some(1.0)), Some(area(0.0, 90.0, 50.0, 92.0)));
    }

    #[test]
    fn a_flying_layer_moves_onto_its_region_and_fades_as_it_lands() {
        let from = ScreenRect { left: 0.0, top: 0.0, width: 400.0, height: 100.0 };
        let to = ScreenRect { left: 1000.0, top: 500.0, width: 4.0, height: 100.0 };
        assert_eq!(flown_to(from, to, 0.0), from);
        let landed_on = flown_to(from, to, 1.0);
        assert!(
            (landed_on.left - to.left).abs() < 1e-9 && (landed_on.width - to.width).abs() < 1e-9
        );
        // Half way: the middle half way, the width shrunk by the root of
        // the ratio.
        let half = flown_to(from, to, 0.5);
        assert!((half.width - 40.0).abs() < 1e-9 && (half.height - 100.0).abs() < 1e-9);
        assert!((half.left + half.width / 2.0 - 601.0).abs() < 1e-9);
        assert_eq!(landed(0.0), 1.0);
        assert_eq!(landed(0.75), 1.0);
        assert!(landed(0.875) > 0.0 && landed(0.875) < 1.0);
        assert_eq!(landed(1.0), 0.0);
    }

    #[test]
    fn a_card_flies_to_its_region_s_widest_piece_or_the_edge_it_comes_in_at() {
        let area = |left, top, right, bottom| PictureBox { left, top, right, bottom };
        // A view of columns 100 to 200 and rows 0 to 50 on 200 by 100 pixels.
        let mapping = Mapping { left: 100.0, top: 0.0, across: 2.0, down: 2.0 };
        let pieces = [
            area(0.0, 0.0, 90.0, 10.0),
            area(150.0, 10.0, 165.0, 20.0),
            area(180.0, 40.0, 400.0, 80.0),
        ];
        let seen = widest_on_layer(pieces.into_iter(), mapping, (200, 100));
        assert_eq!(seen, Some((area(160.0, 80.0, 200.0, 100.0), true)));
        // A piece out of view is seen at the edge of the layer nearest it,
        // on the rows it would be on.
        let seen = widest_on_layer(pieces[..1].iter().copied(), mapping, (200, 100));
        assert_eq!(seen, Some((area(0.0, 0.0, 0.0, 20.0), false)));
        // A wider piece out of view is not given up for one in view, which
        // would show wider only until the camera moved.
        let wider = [pieces[1], area(300.0, 0.0, 900.0, 10.0)];
        let seen = widest_on_layer(wider.into_iter(), mapping, (200, 100));
        assert_eq!(seen, Some((area(200.0, 0.0, 200.0, 20.0), false)));
        assert_eq!(widest_on_layer(std::iter::empty(), mapping, (200, 100)), None);
    }
}
