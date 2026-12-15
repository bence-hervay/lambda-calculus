//! Cards: a component introduced by its title, an example in words from
//! which the parts of its term rise and are put together, the reduction,
//! and the result in words, written after the example.
//!
//! An example's beats come one after another, each a fade or a move of
//! the film's [`Tempo`]: its one easing, a short time for every fade and a
//! long one for every move. The example is written large in the middle;
//! its words move down to the bottom of the card and apart; from the words
//! of every part at once the part's term rises, starting where its words
//! are and as large, and moving to its place, growing to its size and
//! fading in, as the words stay where they are; the words gather into the
//! caption as the terms move together into the one term; the words and the
//! term turn white; the term is reduced; it turns to the colour of the
//! result; and the result's words appear large over it, in that colour,
//! and move and shrink to the end of the caption, after an `=`.

use lambda_diagram::Role;

use super::notation::{Laid, Mark, lay, line};
use crate::camera::LARGEST_PIXEL;
use crate::colour::Rgb;
use crate::motion::{Ink, Mapping, Position, Segment, Shape, Tree, paint};
use crate::picture::PictureBox;
use crate::raster::{Accumulator, Canvas, ScreenRect, TextWriter};
use crate::storyboard::{Beats, Card, Said, StandsFor, Tempo};
use crate::time::{Seconds, progress};

/// The pixels of the font a character is across and a line down:
/// unscii-8's eight.
const GLYPH: f64 = 8.0;

/// The writing of a card laid out: the parts of its example in a line,
/// where each starts across, its result, and the count of its steps.
#[derive(Clone, Debug)]
struct Lines {
    /// Each part of the example.
    parts: Vec<Laid>,
    /// The example in one line.
    example: Laid,
    /// Where each part starts across in it.
    starts: Vec<f64>,
    /// The result.
    result: Option<Laid>,
    /// The count of steps at its widest: of all of them.
    count: Option<Laid>,
    /// The note under the caption.
    note: Option<Laid>,
}

impl Lines {
    fn new(card: &Card, total: Option<u64>) -> Self {
        let parts: Vec<Laid> = card.said.iter().map(|said| lay(&said.text)).collect();
        let (example, starts) = line(&parts);
        Self {
            parts,
            example,
            starts,
            result: card.result.as_ref().map(|result| lay(&result.text)),
            count: total.map(|total| lay(&counted(total))),
            note: card.note.as_ref().map(|(text, _)| lay(text)),
        }
    }

    /// The caption's width and height: the example, ` = ` and the result,
    /// and the count after a space.
    fn caption(&self) -> (f64, f64) {
        let mut width = self.example.width;
        let mut height = self.example.height;
        if let Some(result) = &self.result {
            width += 3.0 + result.width;
            height = height.max(result.height);
        }
        if let Some(count) = &self.count {
            width += 1.0 + count.width;
        }
        (width, height)
    }
}

/// How a count of `steps` is written after the caption.
fn counted(steps: u64) -> String {
    format!("({} β)", super::grouped(steps))
}

/// How much larger than the caption the words of the example are
/// written while they stand apart along the bottom, at most.
const SPREAD: f64 = 1.5;

/// How large the note is written, against the caption.
const NOTE: f64 = 0.6;

/// How much of the room the term of a part takes once it has risen, at
/// most, across its share of the width and down.
const RISEN: (f64, f64) = (0.85, 0.7);

/// How far the black halo around the result's words, written over the
/// term, reaches, in pixels of the font at the scale they are written.
const HALO: f64 = 1.0;

/// Where a card's texts go in a rectangle of `width` × `height`: the
/// scales of the title, the caption, the example written large and apart,
/// the result written large and the note, and the bands the title and the
/// caption take.
#[derive(Clone, Debug)]
pub(super) struct Layout {
    width: f64,
    title: f64,
    caption: f64,
    example: f64,
    spread: f64,
    result: f64,
    note: f64,
    /// The band at the top the title takes.
    pub(super) top: f64,
    /// The band at the bottom the caption and the note take.
    pub(super) bottom: f64,
    /// The part of that band the note takes.
    note_band: f64,
    lines: Lines,
}

impl Layout {
    /// The layout of `card` whose reduction takes `total` steps, if it is
    /// counted, in a rectangle of `width` × `height`.
    pub(super) fn new(card: &Card, (width, height): (f64, f64), total: Option<u64>) -> Self {
        let lines = Lines::new(card, total);
        let caption = lines.caption();
        let title_length = card.title.as_ref().map_or(0, |(text, _)| text.chars().count());
        // The scale at which a line `across` characters wide and `down`
        // high takes `part` of the width, and no more than a line in
        // `rows` of the height for each line it is high.
        let fit = |rows: f64, part: f64, (across, down): (f64, f64)| {
            let wide = if across <= 0.0 { f64::INFINITY } else { part * width / (GLYPH * across) };
            (height / (GLYPH * rows * down.max(1.0))).min(wide)
        };
        let title = fit(11.0, 0.9, (title_length as f64, 1.0));
        let caption_scale = fit(15.0, 0.9, caption);
        let note = lines.note.as_ref().map_or(0.0, |note| {
            (caption_scale * NOTE).min(fit(15.0, 0.9, (note.width, note.height)))
        });
        let top = if card.title.is_some() { GLYPH * title * 1.9 } else { 0.0 };
        let note_band = lines.note.as_ref().map_or(0.0, |laid| GLYPH * note * (laid.height + 0.6));
        let band = GLYPH * caption_scale * (caption.1 + 1.4);
        let bottom = if card.example.is_some() { band + note_band } else { 0.0 };
        // Apart, each part has its share of the width, and the band.
        let count = lines.parts.len().max(1) as f64;
        let spread = lines.parts.iter().fold(caption_scale * SPREAD, |scale, part| {
            let wide = 0.8 * width / count / (GLYPH * part.width.max(1.0));
            let high = band / (GLYPH * (part.height.max(1.0) + 0.4));
            scale.min(wide).min(high)
        });
        let example = fit(4.5, 0.8, (lines.example.width, lines.example.height));
        // The result written large over the term: no larger than the
        // example was.
        let result = lines
            .result
            .as_ref()
            .map_or(example, |result| fit(4.5, 0.8, (result.width, result.height)).min(example));
        Self {
            width,
            title,
            caption: caption_scale,
            example,
            spread,
            result,
            note,
            top,
            bottom: bottom.min((height - top).max(0.0)),
            note_band,
            lines,
        }
    }

    /// Where a line `across` characters wide written at `scale` starts
    /// across, in the middle.
    fn centred(&self, across: f64, scale: f64) -> f64 {
        (self.width - GLYPH * scale * across) / 2.0
    }

    /// The top left of the caption, the whole of it centred in its band.
    fn caption_at(&self, height: f64) -> (f64, f64) {
        let (across, down) = self.lines.caption();
        let band = self.bottom - self.note_band;
        let top = height - self.bottom + (band - GLYPH * self.caption * down) / 2.0;
        (self.centred(across, self.caption), top)
    }

    /// The top left of a piece `down` lines high that starts `left`
    /// characters along the caption.
    fn in_caption(&self, left: f64, down: f64, height: f64) -> (f64, f64) {
        let caption = self.caption_at(height);
        let unit = GLYPH * self.caption;
        (caption.0 + left * unit, caption.1 + (self.lines.caption().1 - down) / 2.0 * unit)
    }

    /// Where the result is written, its top left, and at what scale, when
    /// it has `landed` from 0 to 1: at first large, on the middle of
    /// `over`, and in the end in its place at the end of the caption, its
    /// middle moving straight and its scale changing by a constant ratio.
    fn result_at(&self, over: PictureBox, height: f64, landed: f64) -> Option<((f64, f64), f64)> {
        let result = self.lines.result.as_ref()?;
        let size = |scale: f64| (GLYPH * scale * result.width, GLYPH * scale * result.height);
        let middle = |(left, top): (f64, f64), (across, down): (f64, f64)| {
            (left + across / 2.0, top + down / 2.0)
        };
        let start = centred_on(over, size(self.result));
        let end = self.in_caption(self.lines.example.width + 3.0, result.height, height);
        let (from, to) = (middle(start, size(self.result)), middle(end, size(self.caption)));
        let scale = scaled(self.result, self.caption, landed);
        let (across, down) = size(scale);
        let place =
            (mix(from.0, to.0, landed) - across / 2.0, mix(from.1, to.1, landed) - down / 2.0);
        Some((place, scale))
    }

    /// The middle of the caption's line, down.
    fn caption_middle(&self, height: f64) -> f64 {
        self.caption_at(height).1 + GLYPH * self.caption * self.lines.caption().1 / 2.0
    }

    /// The middle of the room between the title and the caption, down.
    fn middle(&self, height: f64) -> f64 {
        (self.top + height - self.bottom) / 2.0
    }

    /// The top left of `laid` written large at `scale` in the middle.
    fn large(&self, laid: &Laid, scale: f64, height: f64) -> (f64, f64) {
        (self.centred(laid.width, scale), self.middle(height) - GLYPH * scale * laid.height / 2.0)
    }

    /// The middle across of the share of the width the part `index` of
    /// the example has.
    fn share(&self, index: usize) -> f64 {
        let count = self.lines.parts.len().max(1) as f64;
        self.width * (2.0 * index as f64 + 1.0) / (2.0 * count)
    }

    /// The top left of the part `index` of the example written apart
    /// along the bottom, in the middle of its share of the width.
    fn apart(&self, index: usize, height: f64) -> (f64, f64) {
        let part = &self.lines.parts[index];
        (
            self.share(index) - GLYPH * self.spread * part.width / 2.0,
            self.caption_middle(height) - GLYPH * self.spread * part.height / 2.0,
        )
    }
}

fn mix(from: f64, to: f64, amount: f64) -> f64 {
    from + (to - from) * amount
}

/// A scale `amount` of the way from `from` to `to` by a constant ratio.
fn scaled(from: f64, to: f64, amount: f64) -> f64 {
    from * (to / from).powf(amount)
}

/// What a card's texts need to be written.
pub(super) struct Writing<'a> {
    pub(super) canvas: &'a mut Canvas,
    pub(super) scratch: &'a mut Accumulator,
    pub(super) text: &'a TextWriter,
    pub(super) tempo: Tempo,
    /// The layer's rectangle on the frame.
    pub(super) rectangle: ScreenRect,
    /// How much of the layer shows.
    pub(super) opacity: f32,
    /// The steps the card's reduction has taken, and all it takes, if it
    /// counts them.
    pub(super) steps: Option<(u64, u64)>,
    /// The colour every text turns to, and how far, from 0 to 1.
    pub(super) tint: (Rgb, f32),
    /// The box on the layer of the term once its reduction has finished.
    pub(super) finished: Option<PictureBox>,
}

/// Writes `laid` with its top left at `(left, top)` on the frame, a
/// character `scale` times the font's size, in `colour`.
fn write_laid(
    (canvas, scratch, text): (&mut Canvas, &mut Accumulator, &TextWriter),
    laid: &Laid,
    (left, top): (f64, f64),
    scale: f64,
    (colour, opacity): (Rgb, f32),
) {
    if opacity <= 0.0 {
        return;
    }
    let unit = GLYPH * scale;
    for mark in &laid.marks {
        match mark {
            Mark::Text { text: words, at, scale: size } => {
                let place = (left + at.0 * unit, top + at.1 * unit);
                text.write_scaled(
                    (canvas, scratch),
                    &[(words, colour)],
                    place,
                    scale * size,
                    opacity,
                );
            }
            Mark::Block { from, to, opacity: strength } => {
                // At least a pixel each way, however small it is drawn.
                let corner = |x: f64, y: f64| (x.round() as i64, y.round() as i64);
                let (mut near, mut far) = (
                    corner(left + from.0 * unit, top + from.1 * unit),
                    corner(left + to.0 * unit, top + to.1 * unit),
                );
                far.0 = far.0.max(near.0 + 1);
                far.1 = far.1.max(near.1 + 1);
                near.0 = near.0.min(far.0 - 1);
                near.1 = near.1.min(far.1 - 1);
                canvas.blend_rectangle(near, far, colour, opacity * strength);
            }
        }
    }
}

/// The top left, of a box `size` wide and high, that puts its middle on
/// the middle of `to`.
fn centred_on(to: PictureBox, size: (f64, f64)) -> (f64, f64) {
    ((to.left + to.right - size.0) / 2.0, (to.top + to.bottom - size.1) / 2.0)
}

/// Writes the title, the example, its words apart and in the caption, the
/// result, written large over the term and moving to the caption, the
/// count of steps and the note of `card` as they are at `local`, from the
/// start of the shot.
pub(super) fn write_texts(card: &Card, local: Seconds, writing: Writing<'_>) {
    let Writing { canvas, scratch, text, tempo, rectangle, opacity, steps, tint, finished } =
        writing;
    let tinted = |colour: Rgb| colour.blended(tint.0, tint.1);
    let (width, height) = (rectangle.width, rectangle.height);
    let layout = Layout::new(card, (width, height), steps.map(|(_, total)| total));
    let lines = &layout.lines;
    let at = |(left, top): (f64, f64)| (rectangle.left + left, rectangle.top + top);
    let fade = |from: Seconds| progress(local, from, tempo.short, tempo.easing) as f32;
    let moved = |from: Seconds| progress(local, from, tempo.long, tempo.easing);
    if let Some((title, from)) = &card.title {
        let left = layout.centred(title.chars().count() as f64, layout.title);
        let parts = [(title.as_str(), tinted(Rgb::WHITE))];
        let place = at((left, GLYPH * layout.title * 0.45));
        text.write_scaled((canvas, scratch), &parts, place, layout.title, fade(*from) * opacity);
    }
    let in_caption = |left: f64, down: f64| layout.in_caption(left, down, height);
    let Some(beats) = card.example else {
        return;
    };
    let shown = fade(beats.appears) * opacity;
    let (spreads, gathers) = (moved(beats.spreads), moved(beats.gathers));
    let white = moved(beats.whitens) as f32;
    let large = layout.large(&lines.example, layout.example, height);
    let unit_large = GLYPH * layout.example;
    for (index, ((said, part), start)) in
        card.said.iter().zip(&lines.parts).zip(&lines.starts).enumerate()
    {
        let down = (lines.example.height - part.height) / 2.0;
        let written = (large.0 + start * unit_large, large.1 + down * unit_large);
        let apart = layout.apart(index, height);
        let gathered = in_caption(*start, part.height);
        let (place, scale) = if gathers > 0.0 {
            (
                (mix(apart.0, gathered.0, gathers), mix(apart.1, gathered.1, gathers)),
                scaled(layout.spread, layout.caption, gathers),
            )
        } else {
            (
                (mix(written.0, apart.0, spreads), mix(written.1, apart.1, spreads)),
                scaled(layout.example, layout.spread, spreads),
            )
        };
        let colour = tinted(said.colour.blended(Rgb::WHITE, white));
        write_laid((canvas, scratch, text), part, at(place), scale, (colour, shown));
    }
    if let (Some((now, _)), Some(count)) = (steps, &lines.count) {
        // The count follows the caption once everything has turned white,
        // a character after where the result goes.
        let across =
            lines.example.width + lines.result.as_ref().map_or(0.0, |result| 3.0 + result.width);
        let corner = at(in_caption(across + 1.0, count.height));
        let words = lay(&counted(now));
        let shown = fade(beats.whitens) * opacity;
        write_laid(
            (canvas, scratch, text),
            &words,
            corner,
            layout.caption,
            (tinted(Rgb::grey(0.75)), shown),
        );
    }
    if let (Some(outcome), Some(result)) = (&card.result, &lines.result) {
        // The words appear large over the term, fading in, are held a
        // moment, and move and shrink to their place in the caption, as
        // the `=` before them fades in.
        let appeared = fade(outcome.lands) * opacity;
        let held =
            Seconds::new(outcome.lands.get() + 2.0 * tempo.short.get()).unwrap_or(outcome.lands);
        let landed = moved(held);
        let over = finished.unwrap_or_else(|| {
            let (top, bottom) = (layout.top, height - layout.bottom);
            PictureBox { left: 0.0, top, right: width, bottom }
        });
        let (place, scale) = layout.result_at(over, height, landed).expect("a result is laid");
        let colour = tinted(outcome.colour);
        if appeared > 0.0 {
            // A short black halo keeps the words clear of the term under
            // them.
            let reach = HALO * scale;
            let around = [-1.0, 0.0, 1.0];
            for (x, y) in around.into_iter().flat_map(|x| around.map(|y| (x, y))) {
                if (x, y) == (0.0, 0.0) {
                    continue;
                }
                let shifted = at((place.0 + x * reach, place.1 + y * reach));
                write_laid((canvas, scratch, text), result, shifted, scale, (Rgb::BLACK, appeared));
            }
        }
        write_laid((canvas, scratch, text), result, at(place), scale, (colour, appeared));
        let equals = at(in_caption(lines.example.width + 1.0, 1.0));
        let parts = [("=", tinted(Rgb::WHITE))];
        let shown = landed as f32 * opacity;
        text.write_scaled((canvas, scratch), &parts, equals, layout.caption, shown);
    }
    if let (Some((_, from)), Some(note)) = (&card.note, &lines.note) {
        let left = layout.centred(note.width, layout.note);
        let top = height - layout.note_band
            + (layout.note_band - GLYPH * layout.note * note.height) / 2.0
            - GLYPH * layout.note * 0.2;
        let colour = tinted(Rgb::grey(0.55));
        write_laid(
            (canvas, scratch, text),
            note,
            at((left, top)),
            layout.note,
            (colour, fade(*from) * opacity),
        );
    }
}

/// The box on the layer of the term of each part of `card`'s example once
/// it has risen, over its words in the middle of the room: its own lines,
/// `own`, drawn at the scales `mapping` draws the whole term at, grown or
/// shrunk alike to take as much of the room as it may, but no pixel of the
/// picture larger than the largest a camera draws.
pub(super) fn risen_boxes(
    card: &Card,
    (width, height): (f64, f64),
    own: &[Option<PictureBox>],
    mapping: Mapping,
) -> Vec<Option<PictureBox>> {
    let layout = Layout::new(card, (width, height), None);
    let count = card.said.len().max(1) as f64;
    let room = (width / count * RISEN.0, (height - layout.top - layout.bottom).max(1.0) * RISEN.1);
    let largest = height * LARGEST_PIXEL;
    let middle = layout.middle(height);
    own.iter()
        .enumerate()
        .map(|(index, own)| {
            let own = (*own)?;
            let size = ((own.right - own.left).max(1.0), (own.bottom - own.top).max(1.0));
            let factor = (room.0 / (size.0 * mapping.across))
                .min(room.1 / (size.1 * mapping.down))
                .min(largest / mapping.across)
                .min(largest / mapping.down);
            let (across, down) = (size.0 * mapping.across * factor, size.1 * mapping.down * factor);
            let centre = layout.share(index);
            Some(PictureBox {
                left: centre - across / 2.0,
                top: middle - down / 2.0,
                right: centre + across / 2.0,
                bottom: middle + down / 2.0,
            })
        })
        .collect()
}

/// The box on the layer of each part of `card`'s example written apart
/// along the bottom, in a rectangle `width` × `height`.
pub(super) fn word_boxes(card: &Card, (width, height): (f64, f64)) -> Vec<PictureBox> {
    let layout = Layout::new(card, (width, height), None);
    (0..layout.lines.parts.len())
        .map(|index| {
            let (left, top) = layout.apart(index, height);
            let part = &layout.lines.parts[index];
            PictureBox {
                left,
                top,
                right: left + GLYPH * layout.spread * part.width,
                bottom: top + GLYPH * layout.spread * part.height,
            }
        })
        .collect()
}

/// For each position of `tree`, the term of a component applied to
/// `arguments`, the last outermost, or to every argument along the spine
/// if their number is not known, which of `said` it is a part of: the one
/// that stands for its argument, or the one that stands for the rest; none
/// if no words stand for it.
pub(super) fn said_parts(tree: &Tree, arguments: Option<u32>, said: &[Said]) -> Vec<Option<usize>> {
    let places = tree.places();
    let rest = said.iter().position(|said| said.stands_for == StandsFor::Rest);
    let mut parts = vec![rest; places.len()];
    let mut at = Position::ROOT;
    let mut found = Vec::new();
    while let Shape::App { argument } = tree.place(at).shape
        && arguments.is_none_or(|arguments| found.len() < arguments as usize)
    {
        found.push(argument);
        at = at.next();
    }
    found.reverse();
    for (index, words) in said.iter().enumerate() {
        if let StandsFor::Argument(number) = words.stands_for
            && let Some(&argument) = found.get(number as usize - 1)
        {
            parts[argument.index()..tree.place(argument).end.index()].fill(Some(index));
        }
    }
    parts
}

/// The box of each part of `tree`, `parts` saying which position is in
/// which, of its own lines: the applications around a part lengthen the
/// lines of its variables, and those lengthenings are left out.
pub(super) fn said_boxes(
    tree: &Tree,
    parts: &[Option<usize>],
    count: usize,
) -> Vec<Option<PictureBox>> {
    let mut boxes: Vec<Option<PictureBox>> = vec![None; count];
    for stroke in tree.strokes() {
        if matches!(stroke.role, Role::FunctionStemExtension | Role::ArgumentStemExtension) {
            continue;
        }
        if let Some(part) = parts[stroke.position.index()] {
            let own = &mut boxes[part];
            *own = Some(own.map_or(stroke.rectangle, |own| own.union(stroke.rectangle)));
        }
    }
    boxes
}

/// The colour of the part `part` of the first state at `local`: the
/// colour of its words, turning white as the example does.
pub(super) fn part_colour(card: &Card, part: Option<usize>, local: Seconds, tempo: Tempo) -> Rgb {
    let white = card
        .example
        .map_or(1.0, |beats| progress(local, beats.whitens, tempo.long, tempo.easing) as f32);
    part.and_then(|index| card.said.get(index))
        .map_or(Rgb::WHITE, |said| said.colour.blended(Rgb::WHITE, white))
}

/// The box of a term that rises from `words` to `risen`, `amount` of the
/// way, from 0 to 1: at first as large as fits in the words, on their
/// middle, and in the end the box it rises to, its middle moving straight
/// and its size growing by a constant ratio.
fn rising_box(words: PictureBox, risen: PictureBox, amount: f64) -> PictureBox {
    let size = ((risen.right - risen.left).max(1e-6), (risen.bottom - risen.top).max(1e-6));
    let fits = ((words.right - words.left) / size.0).min((words.bottom - words.top) / size.1);
    let factor = scaled(fits.max(1e-6), 1.0, amount);
    let middle = |near: f64, far: f64| (near + far) / 2.0;
    let centre = (
        mix(middle(words.left, words.right), middle(risen.left, risen.right), amount),
        mix(middle(words.top, words.bottom), middle(risen.top, risen.bottom), amount),
    );
    let (across, down) = (size.0 * factor / 2.0, size.1 * factor / 2.0);
    PictureBox {
        left: centre.0 - across,
        top: centre.1 - down,
        right: centre.0 + across,
        bottom: centre.1 + down,
    }
}

/// Draws the first state's lines, `inks`, one for each position, part by
/// part as the example's beats place them at `local`: the term of each
/// part, as it rises, from its words, `words`, to its box over them,
/// `risen`, growing and fading in; and as the words gather, moving and
/// growing or shrinking to its place in the term that `mapping` draws, the
/// lines that the applications around it lengthen growing down to it.
/// What no words stand for fades in as they gather.
pub(super) fn draw_parts(
    (beats, tempo): (Beats, Tempo),
    (inks, parts, own): (&[Ink], &[Option<usize>], &[Option<PictureBox>]),
    (mapping, risen, words): (Mapping, &[Option<PictureBox>], &[PictureBox]),
    local: Seconds,
    accumulator: &mut Accumulator,
) {
    let gathered = progress(local, beats.gathers, tempo.long, tempo.easing);
    let unsaid: Vec<Ink> = inks
        .iter()
        .zip(parts)
        .filter(|&(_, part)| part.is_none())
        .map(|(ink, _)| Ink { opacity: ink.opacity * gathered as f32, ..*ink })
        .collect();
    paint(&unsaid, mapping, accumulator);
    let rising = progress(local, beats.rises, tempo.long, tempo.easing);
    if rising <= 0.0 {
        return;
    }
    for (index, whole) in own.iter().enumerate() {
        let (Some(whole), Some(Some(to))) = (*whole, risen.get(index).copied()) else {
            continue;
        };
        let from = words.get(index).map_or(to, |&words| rising_box(words, to, rising));
        // The lines the applications around the part lengthen grow down
        // as it lands.
        let reach = |end: f64| whole.bottom + (end - whole.bottom).max(0.0) * gathered;
        let part: Vec<Ink> = inks
            .iter()
            .zip(parts)
            .filter(|&(_, part)| *part == Some(index))
            .map(|(ink, _)| {
                let segment = match ink.segment() {
                    Segment::Down { column, top, bottom } if bottom > whole.bottom => {
                        Segment::Down { column, top, bottom: reach(bottom) }
                    }
                    segment => segment,
                };
                Ink::resting(segment, ink.colour, ink.opacity * rising as f32, ink.emphasised)
            })
            .collect();
        let (picture_width, picture_height) =
            ((whole.right - whole.left).max(1.0), (whole.bottom - whole.top).max(1.0));
        let start = (
            ((from.right - from.left) / picture_width).max(1e-6),
            ((from.bottom - from.top) / picture_height).max(1e-6),
        );
        let (across, down) =
            (scaled(start.0, mapping.across, gathered), scaled(start.1, mapping.down, gathered));
        let centre = ((whole.left + whole.right) / 2.0, (whole.top + whole.bottom) / 2.0);
        let landed =
            ((centre.0 - mapping.left) * mapping.across, (centre.1 - mapping.top) * mapping.down);
        let at = (
            mix((from.left + from.right) / 2.0, landed.0, gathered),
            mix((from.top + from.bottom) / 2.0, landed.1, gathered),
        );
        let moving =
            Mapping { left: centre.0 - at.0 / across, top: centre.1 - at.1 / down, across, down };
        paint(&part, moving, accumulator);
    }
}

#[cfg(test)]
mod tests {
    use lambda_diagram::{Layouter, Style};
    use lambda_syntax::named::parse;
    use lambda_term::TermStore;

    use super::*;
    use crate::motion::TreeLimit;
    use crate::storyboard::Outcome;

    fn said(text: &str, stands_for: StandsFor) -> Said {
        Said { text: text.into(), stands_for, colour: Rgb::grey(0.5) }
    }

    #[test]
    fn the_words_of_an_example_stand_for_the_arguments_and_the_rest() {
        let mut store = TermStore::new();
        // A component `λa b. a`, bound as a definition, applied to two
        // arguments.
        let term = parse("(λk. k) (λa b. a) (λx. x) (λy z. z)", &mut store).unwrap();
        let mut layouter = Layouter::new(Style::Standard);
        let tree = Tree::new(&mut layouter, &store, term, TreeLimit::DEFAULT).unwrap();
        let said = [
            said("x", StandsFor::Argument(1)),
            said("plus", StandsFor::Rest),
            said("y", StandsFor::Argument(2)),
        ];
        let parts = said_parts(&tree, Some(2), &said);
        // The three applications, `λk`, `k` and the definition, then the
        // first argument `λx. x` and the second `λy z. z`.
        assert_eq!(parts.len(), 13);
        assert_eq!(&parts[..8], [Some(1); 8]);
        assert_eq!(&parts[8..10], [Some(0); 2]);
        assert_eq!(&parts[10..], [Some(2); 3]);
        // With no words for the rest, it has none.
        let parts = said_parts(&tree, Some(2), &said[..1]);
        assert_eq!(parts.iter().filter(|part| part.is_some()).count(), 2);
        // Not knowing how many arguments there are, every one along the
        // spine is taken for one: the definition is the first.
        let parts = said_parts(&tree, None, &said);
        assert_eq!(&parts[5..8], [Some(0); 3]);
        assert_eq!(&parts[8..10], [Some(2); 2]);
    }

    fn beats() -> Beats {
        let at = |seconds| Seconds::new(seconds).unwrap();
        Beats {
            appears: at(0.0),
            spreads: at(1.0),
            rises: at(2.5),
            gathers: at(4.0),
            whitens: at(5.5),
        }
    }

    #[test]
    fn a_card_keeps_its_caption_title_note_and_words_inside_it() {
        let card = Card {
            title: Some(("floating-point addition".into(), Seconds::ZERO)),
            example: Some(beats()),
            said: vec![
                said("1.5", StandsFor::Argument(2)),
                said("+", StandsFor::Rest),
                said("2.25", StandsFor::Argument(3)),
            ],
            result: Some(Outcome {
                text: "3.75".into(),
                colour: Rgb::WHITE,
                turns: Seconds::ZERO,
                unfolds: None,
                lands: Seconds::ZERO,
            }),
            note: Some(("in unary, it would not fit".into(), Seconds::ZERO)),
        };
        for size in [(1824.0, 474.0), (400.0, 200.0)] {
            let layout = Layout::new(&card, size, Some(601));
            let (left, top) = layout.caption_at(size.1);
            let caption =
                "1.5 + 2.25 = 3.75 (601 β)".chars().count() as f64 * GLYPH * layout.caption;
            assert!((layout.lines.caption().0 * GLYPH * layout.caption - caption).abs() < 1e-9);
            assert!(left >= 0.0 && left + caption <= size.0);
            assert!(top >= size.1 - layout.bottom && top + GLYPH * layout.caption <= size.1);
            assert!(layout.top + layout.bottom < size.1);
            // The note under the caption, inside the card.
            assert!(layout.note > 0.0 && layout.note < layout.caption);
            assert!(top + GLYPH * layout.caption <= size.1 - layout.note_band);
            // The words apart along the bottom, each in its share, none
            // over another, larger than in the caption.
            assert!(layout.spread >= layout.caption);
            let apart: Vec<(f64, f64)> = (0..3)
                .map(|index| {
                    let (left, top) = layout.apart(index, size.1);
                    let part = &layout.lines.parts[index];
                    assert!(top >= size.1 - layout.bottom && top <= size.1);
                    (left, left + GLYPH * layout.spread * part.width)
                })
                .collect();
            assert!(apart.windows(2).all(|pair| pair[0].1 < pair[1].0));
            assert!(apart[0].0 >= 0.0 && apart[2].1 <= size.0);
        }
    }

    #[test]
    fn the_term_of_each_part_rises_over_its_words_inside_the_room() {
        let card = Card {
            title: Some(("a".into(), Seconds::ZERO)),
            example: Some(beats()),
            said: vec![said("x", StandsFor::Argument(1)), said("f", StandsFor::Rest)],
            ..Card::default()
        };
        let size = (1824.0, 474.0);
        let layout = Layout::new(&card, size, None);
        let own = [
            Some(PictureBox { left: 0.0, top: 0.0, right: 10.0, bottom: 4.0 }),
            Some(PictureBox { left: 0.0, top: 0.0, right: 4000.0, bottom: 30.0 }),
        ];
        let mapping = Mapping { left: 0.0, top: 0.0, across: 0.4, down: 2.0 };
        let risen = risen_boxes(&card, size, &own, mapping);
        for (index, (risen, own)) in risen.iter().zip(&own).enumerate() {
            let risen = risen.unwrap();
            let own = own.unwrap();
            // Over its words, in the room, in its share of the width.
            let middle = (risen.left + risen.right) / 2.0;
            assert!((middle - layout.share(index)).abs() < 1e-9);
            assert!(risen.top >= layout.top && risen.bottom <= size.1 - layout.bottom);
            assert!(risen.right - risen.left <= size.0 / 2.0);
            // At the term's scales, grown or shrunk alike.
            let across = (risen.right - risen.left) / (own.right - own.left);
            let down = (risen.bottom - risen.top) / (own.bottom - own.top);
            assert!((across / down - mapping.across / mapping.down).abs() < 1e-9);
        }
        // The small one grows only as far as the largest pixel.
        let small = risen[0].unwrap();
        assert!((small.bottom - small.top) / 4.0 <= size.1 * LARGEST_PIXEL + 1e-9);
    }

    #[test]
    fn a_term_rises_from_as_large_as_fits_in_its_words_to_its_place() {
        let words = PictureBox { left: 100.0, top: 400.0, right: 160.0, bottom: 420.0 };
        let risen = PictureBox { left: 300.0, top: 100.0, right: 700.0, bottom: 200.0 };
        let middle =
            |box_: PictureBox| ((box_.left + box_.right) / 2.0, (box_.top + box_.bottom) / 2.0);
        let size = |box_: PictureBox| (box_.right - box_.left, box_.bottom - box_.top);
        let start = rising_box(words, risen, 0.0);
        // On the words, as large as fits in them, in the risen term's
        // proportions.
        assert_eq!(middle(start), middle(words));
        assert!((size(start).0 - 60.0).abs() < 1e-9 && (size(start).1 - 15.0).abs() < 1e-9);
        assert_eq!(rising_box(words, risen, 1.0), risen);
        // Its middle moves straight, and it only grows.
        let mut last = size(start).0;
        for step in 1..=10 {
            let amount = f64::from(step) / 10.0;
            let between = rising_box(words, risen, amount);
            let (from, to, at) = (middle(words), middle(risen), middle(between));
            assert!(
                ((at.0 - from.0) * (to.1 - from.1) - (at.1 - from.1) * (to.0 - from.0)).abs()
                    < 1e-6
            );
            let (across, down) = size(between);
            assert!((across / down - 4.0).abs() < 1e-9);
            assert!(across >= last);
            last = across;
        }
    }

    #[test]
    fn a_result_is_written_large_over_the_term_and_lands_at_the_end_of_the_caption() {
        let card = Card {
            title: Some(("binary addition".into(), Seconds::ZERO)),
            example: Some(beats()),
            said: vec![
                said("2048", StandsFor::Argument(1)),
                said("+", StandsFor::Rest),
                said("2056", StandsFor::Argument(2)),
            ],
            result: Some(Outcome {
                text: "4104".into(),
                colour: Rgb::WHITE,
                turns: Seconds::ZERO,
                unfolds: None,
                lands: Seconds::ZERO,
            }),
            note: None,
        };
        let size = (1824.0, 474.0);
        let layout = Layout::new(&card, size, None);
        let over = PictureBox { left: 600.0, top: 150.0, right: 1200.0, bottom: 300.0 };
        let result = layout.lines.result.as_ref().unwrap();
        let ((left, top), scale) = layout.result_at(over, size.1, 0.0).unwrap();
        // Large, on the middle of the term, and no larger than the example.
        assert!(scale > layout.caption && scale <= layout.example);
        let middle =
            (left + GLYPH * scale * result.width / 2.0, top + GLYPH * scale * result.height / 2.0);
        assert!((middle.0 - 900.0).abs() < 1e-9 && (middle.1 - 225.0).abs() < 1e-9);
        // In the end, at the caption's scale, after the example and an `=`.
        let (place, scale) = layout.result_at(over, size.1, 1.0).unwrap();
        assert!((scale - layout.caption).abs() < 1e-9);
        let end = layout.in_caption(layout.lines.example.width + 3.0, result.height, size.1);
        assert!((place.0 - end.0).abs() < 1e-9 && (place.1 - end.1).abs() < 1e-9);
        // It shrinks all the way.
        let scales: Vec<f64> = (0..=10)
            .map(|step| layout.result_at(over, size.1, f64::from(step) / 10.0).unwrap().1)
            .collect();
        assert!(scales.windows(2).all(|pair| pair[1] <= pair[0]));
    }
}
