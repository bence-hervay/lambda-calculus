//! Cards: a component introduced by its title, an example in words from
//! which the parts of its term rise and are put together, the reduction,
//! and the result in words, written after the example.
//!
//! An example's beats come one after another, each a fade or a move of
//! the film's [`Tempo`]: its one easing, a short time for every fade and a
//! long one for every move. The example is written large in the middle;
//! its words move down to the bottom of the card and apart; from the words
//! of every part at once the part's term rises, a closed term drawn as it
//! is drawn on its own, starting where its words are and as large, and
//! moving to its place, growing to its size and fading in, as the words
//! stay where they are; the words gather into the caption as the terms
//! move together onto the base that joins them, the applications and the
//! lines down to them, white, which fades in where it stays; the words and
//! the term turn white; the term is reduced, the bits of binary lambda
//! calculus of the term it has reached in the card's top right corner
//! below its count of beta-steps; it turns to the colour of the result;
//! and the result's words appear over it, in that colour, fading in as
//! they set off and then whole, over everything on the card, moving and
//! shrinking to the end of the caption, after an `=`.

use super::Count;
use super::counter::Columns;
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

/// The counts a card writes in its corner: the beta-steps its reduction
/// has taken, and the bits of binary lambda calculus of the term they
/// have reached.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Counts {
    pub(super) steps: u64,
    pub(super) bits: u64,
}

impl Counts {
    /// The counts as written, from the top: the steps, and the bits.
    fn written(self) -> [Count; 2] {
        [Count::steps(self.steps), Count::bits(self.bits)]
    }

    /// How many characters across they are, set in their columns.
    fn across(self) -> usize {
        Columns::of(&self.written()).across()
    }
}

/// The widest writing of any card of a film, in characters: the longest
/// title, and the widest counts at their most if any card counts. Every
/// card's title and counts are written at the scales at which these two
/// fit side by side on it, so that cards of one size write them alike.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Widest {
    pub(super) title: usize,
    pub(super) counts: Option<usize>,
    /// How much of its counts a card writes now, from 1, all of them, to
    /// 0, none, when its title has the room they leave.
    pub(super) counting: f64,
}

impl Default for Widest {
    fn default() -> Self {
        Self { title: 0, counts: None, counting: 1.0 }
    }
}

impl Widest {
    /// The same writing, of which a card writes `share` of the counts.
    pub(super) const fn counting(self, share: f64) -> Self {
        Self { counting: share, ..self }
    }

    /// The widest writing of `cards`, each with its counts at their most
    /// if it counts.
    pub(super) fn of<'a>(cards: impl IntoIterator<Item = (&'a Card, Option<Counts>)>) -> Self {
        cards.into_iter().fold(Self::default(), |widest, (card, most)| {
            let title = card.title.as_ref().map_or(0, |(text, _)| text.chars().count());
            let counts = match (widest.counts, most.map(Counts::across)) {
                (Some(one), Some(other)) => Some(one.max(other)),
                (one, other) => one.or(other),
            };
            Self { title: widest.title.max(title), counts, ..widest }
        })
    }
}

/// The writing of a card laid out: the parts of its example in a line,
/// where each starts across, its result, and its counts.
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
    /// How many characters the widest counts of any card of the film are
    /// at their most, written in the card's corner, if the card writes
    /// them at all.
    counts: Option<f64>,
    /// How much of them it writes.
    counting: f64,
}

impl Lines {
    fn new(card: &Card, widest: Widest) -> Self {
        let parts: Vec<Laid> = card.said.iter().map(|said| lay(&said.text)).collect();
        let (example, starts) = line(&parts);
        Self {
            parts,
            example,
            starts,
            result: card.result.as_ref().map(|result| lay(&result.text)),
            counts: widest.counts.filter(|_| widest.counting > 0.0).map(|across| across as f64),
            counting: widest.counting.clamp(0.0, 1.0),
        }
    }

    /// The caption's width and height: the example, ` = ` and the result.
    fn caption(&self) -> (f64, f64) {
        let mut width = self.example.width;
        let mut height = self.example.height;
        if let Some(result) = &self.result {
            width += 3.0 + result.width;
            height = height.max(result.height);
        }
        (width, height)
    }
}

/// The scales of the title and of the counts on a card of `width` ×
/// `height` among cards whose longest title is `title` characters and
/// whose widest counts are `counts`, if any card counts, of which it
/// writes `counting`: each as large as a line of its own fits the card's
/// height, the title in [`TITLE_ROWS`] and the counts in
/// [`CAPTION_ROWS`], unless the longest title and that share of the widest
/// counts would not then fit side by side, a character of the counts apart
/// and each its margin from its edge, when both are shrunk alike until
/// they do. A card that writes no counts writes its title as large as fits
/// it alone.
fn title_and_counts(
    (counts, counting): (Option<f64>, f64),
    title: usize,
    (width, height): (f64, f64),
) -> (f64, f64) {
    let (title_high, counts_high) =
        (height / (GLYPH * TITLE_ROWS), height / (GLYPH * CAPTION_ROWS));
    let margins = 2.0 * margin(height);
    let counted = counts.map_or(0.0, |across| counting * counts_high * (across + 1.0));
    let wide = GLYPH * (title_high * title as f64 + counted);
    let shrunk = if wide > 0.0 { ((width - margins).max(0.0) / wide).min(1.0) } else { 1.0 };
    (title_high * shrunk, counts_high * shrunk)
}

/// How far every card `height` high writes its texts from its edges: the
/// title from the top and the left, the counts from the top and the
/// right, and the lowest line of its writing from the bottom. As far as
/// the lowest line of a caption of one line, as large as fits the height,
/// stands from the bottom edge, its band a title's margin above it at its
/// largest: so that cards of one size write alike, however long their
/// words.
fn margin(height: f64) -> f64 {
    let (title, caption) = (height / (GLYPH * TITLE_ROWS), height / (GLYPH * CAPTION_ROWS));
    GLYPH * (title * TITLE_MARGIN + caption * BAND_LEADING / 2.0)
}

/// How many lines of the caption's height its band is higher than the
/// caption, half above it and half below.
const BAND_LEADING: f64 = 1.4;

/// How much larger than the caption the words of the example are
/// written while they stand apart along the bottom, at most.
const SPREAD: f64 = 1.5;

/// How many of their lines high a card is, at the least, for a caption of
/// one line, and for the counts.
const CAPTION_ROWS: f64 = 15.0;

/// How many of its lines high a card is, at the least, for the title.
const TITLE_ROWS: f64 = 11.0;

/// How far the count of steps stands above the count of bits, in lines of
/// their height.
const COUNT_LEADING: f64 = 0.5;

/// How much of the room the term of a part takes once it has risen, at
/// most, across its share of the width and down.
const RISEN: (f64, f64) = (0.85, 0.7);

/// How far the term's room starts below the title, and below the counts,
/// in lines of the title's height; and how much of a card's [`margin`] a
/// title as large as fits the height makes up.
const TITLE_MARGIN: f64 = 0.45;

/// Where a card's texts go in a rectangle of `width` × `height`: the
/// scales of the title, the caption, the example written large and apart,
/// the result written large and the counts, and the bands the title and
/// the counts, and the caption, take. Every card's texts are laid out by
/// this one rule, from its title, its example and its result, and the
/// widest title and counts of the film's cards alone.
#[derive(Clone, Debug)]
pub(super) struct Layout {
    width: f64,
    title: f64,
    caption: f64,
    example: f64,
    spread: f64,
    result: f64,
    count: f64,
    /// The band at the top the title and the counts take.
    pub(super) top: f64,
    /// The band at the bottom the caption takes, and the edge under it.
    pub(super) bottom: f64,
    /// The clear edge under the caption.
    edge: f64,
    /// How far the title stands from the top edge: as far as the lowest
    /// line of the writing from the bottom edge.
    title_top: f64,
    lines: Lines,
}

impl Layout {
    /// The layout of `card` in a rectangle of `width` × `height`, among
    /// cards whose writing is at most `widest`.
    pub(super) fn new(card: &Card, (width, height): (f64, f64), widest: Widest) -> Self {
        let lines = Lines::new(card, widest);
        let caption = lines.caption();
        let titled = card.title.is_some();
        // The scale at which a line `across` characters wide and `down`
        // high takes `part` of the width, and no more than a line in
        // `rows` of the height for each line it is high.
        let fit = |rows: f64, part: f64, (across, down): (f64, f64)| {
            let wide = if across <= 0.0 { f64::INFINITY } else { part * width / (GLYPH * across) };
            (height / (GLYPH * rows * down.max(1.0))).min(wide)
        };
        let own = card.title.as_ref().map_or(0, |(text, _)| text.chars().count());
        let longest = widest.title.max(own);
        let margin = margin(height);
        let (title, counts) =
            title_and_counts((lines.counts, lines.counting), longest, (width, height));
        let caption_scale = fit(CAPTION_ROWS, 0.9, caption)
            .min(0.95 * width / (GLYPH * caption.0.max(f64::MIN_POSITIVE)));
        let top = if titled { margin + GLYPH * title * (1.0 + TITLE_MARGIN) } else { 0.0 };
        let band = GLYPH * caption_scale * (caption.1 + BAND_LEADING);
        let edge = margin - GLYPH * caption_scale * BAND_LEADING / 2.0;
        let bottom = if card.example.is_some() { band + edge } else { 0.0 };
        // Apart, each part has its share of the width, and the band from
        // its top to the caption's foot.
        let count = lines.parts.len().max(1) as f64;
        let above_foot = (band + GLYPH * caption_scale * caption.1) / 2.0;
        let spread = lines.parts.iter().fold(caption_scale * SPREAD, |scale, part| {
            let wide = 0.8 * width / count / (GLYPH * part.width.max(1.0));
            let high = above_foot / (GLYPH * (part.height.max(1.0) + 0.2));
            scale.min(wide).min(high)
        });
        let example = fit(4.5, 0.8, (lines.example.width, lines.example.height));
        // The result written large over the term: no larger than the
        // example was.
        let result = lines
            .result
            .as_ref()
            .map_or(example, |result| fit(4.5, 0.8, (result.width, result.height)).min(example));
        let mut layout = Self {
            width,
            title,
            caption: caption_scale,
            example,
            spread,
            result,
            count: counts,
            top,
            bottom,
            edge,
            title_top: margin,
            lines,
        };
        // The lowest line of the writing stands as far from the bottom
        // edge as the title from the top.
        if card.example.is_some() {
            let below = layout.below(height);
            layout.edge += margin - below;
            layout.bottom += margin - below;
        }
        // The term's room starts as far below the counts as below the
        // title, as far as the card writes them.
        if layout.lines.counts.is_some() {
            let below = layout.title_top + GLYPH * layout.count * (2.0 + COUNT_LEADING);
            let counted = layout.top.max(below + GLYPH * layout.title * TITLE_MARGIN);
            layout.top += (counted - layout.top) * layout.lines.counting;
        }
        layout.bottom = layout.bottom.min((height - layout.top).max(0.0));
        layout
    }

    /// The top of the title: its margin from the card's top edge.
    #[cfg(test)]
    const fn title_top(&self) -> f64 {
        self.title_top
    }

    /// The top left of the title: as far from the left edge as from the
    /// top, and as the counts from the right.
    const fn title_at(&self) -> (f64, f64) {
        (self.title_top, self.title_top)
    }

    /// How far the caption's foot stands from the bottom edge of a card
    /// `height` high.
    fn below(&self, height: f64) -> f64 {
        let (_, down) = self.lines.caption();
        height - (self.caption_at(height, 0.0).1 + GLYPH * self.caption * down)
    }

    /// The top left of `count`, the line `line` of the counts from the
    /// top, set in `columns`, in the card's top right corner: the right end
    /// of the counts and their top the title's margin from the card's
    /// edges, so that every number grows to the left as it counts, its
    /// words still, half a line below the line above.
    fn count_at(&self, columns: Columns, count: &Count, line: usize) -> (f64, f64) {
        let unit = GLYPH * self.count;
        let margin = self.title_top;
        let top = margin + line as f64 * (1.0 + COUNT_LEADING) * unit;
        let left = self.width - margin - columns.across() as f64 * unit;
        (left + columns.start(count) as f64 * unit, top)
    }

    /// The result at `local`: its top left, its scale and how much of it
    /// shows, from 0 to 1. From when it lands, over the tempo's long time
    /// and on its easing, it moves from the middle of `over` to its place
    /// after the caption's `=`, shrinking from large to the caption's size;
    /// it fades in over the tempo's short time as it sets off, so that it
    /// goes on its way whole, over everything on the card.
    fn result_shown(
        &self,
        over: PictureBox,
        height: f64,
        (lands, tempo): (Seconds, Tempo),
        local: Seconds,
    ) -> Option<((f64, f64), f64, f32)> {
        let landed = progress(local, lands, tempo.long, tempo.easing);
        let (place, scale) = self.result_at(over, height, landed)?;
        let shown = progress(local, lands, tempo.short, tempo.easing);
        Some((place, scale, shown as f32))
    }

    /// Where a line `across` characters wide written at `scale` starts
    /// across, in the middle.
    fn centred(&self, across: f64, scale: f64) -> f64 {
        (self.width - GLYPH * scale * across) / 2.0
    }

    /// The top left of the caption when its result has `landed`, from 0
    /// to 1: in the middle of its band down, and across where the example
    /// alone is in the middle, at first, and in the end where the example,
    /// `=` and the result are; the example sliding from one to the other as
    /// the result lands.
    fn caption_at(&self, height: f64, landed: f64) -> (f64, f64) {
        let (across, down) = self.lines.caption();
        let band = self.bottom - self.edge;
        let top = height - self.bottom + (band - GLYPH * self.caption * down) / 2.0;
        let alone = self.centred(self.lines.example.width, self.caption).max(0.0);
        (mix(alone, self.centred(across, self.caption).max(0.0), landed), top)
    }

    /// The top left of a piece `down` lines high that starts `left`
    /// characters along the caption, when its result has `landed`.
    fn in_caption(&self, left: f64, down: f64, height: f64, landed: f64) -> (f64, f64) {
        let caption = self.caption_at(height, landed);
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
        let end = self.in_caption(self.lines.example.width + 3.0, result.height, height, 1.0);
        let (from, to) = (middle(start, size(self.result)), middle(end, size(self.caption)));
        let scale = scaled(self.result, self.caption, landed);
        let (across, down) = size(scale);
        let place =
            (mix(from.0, to.0, landed) - across / 2.0, mix(from.1, to.1, landed) - down / 2.0);
        Some((place, scale))
    }

    /// The middle of the caption's line, down.
    fn caption_middle(&self, height: f64) -> f64 {
        self.caption_at(height, 0.0).1 + GLYPH * self.caption * self.lines.caption().1 / 2.0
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
    /// along the bottom, in the middle of its share of the width: on the
    /// middle of the caption's line, but no lower than the caption's foot,
    /// so that it keeps the caption's margin from the bottom edge, nor
    /// higher than the caption's band.
    fn apart(&self, index: usize, height: f64) -> (f64, f64) {
        let part = &self.lines.parts[index];
        let high = GLYPH * self.spread * part.height;
        let foot = self.caption_at(height, 0.0).1 + GLYPH * self.caption * self.lines.caption().1;
        let top =
            (self.caption_middle(height) - high / 2.0).min(foot - high).max(height - self.bottom);
        (self.share(index) - GLYPH * self.spread * part.width / 2.0, top)
    }
}

fn mix(from: f64, to: f64, amount: f64) -> f64 {
    from + (to - from) * amount
}

/// A scale `amount` of the way from `from` to `to` by a constant ratio.
fn scaled(from: f64, to: f64, amount: f64) -> f64 {
    from * (to / from).powf(amount)
}

/// Which of a card's texts are written: those under its term, still or
/// moving, or the result, which moves over it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Lettering {
    /// The title, the example, its words apart and in the caption, the
    /// `=` and the counts: under the term, which no text covers.
    Under,
    /// The result, moving from over the term to the caption.
    Over,
}

/// What a card's texts need to be written.
pub(super) struct Writing<'a> {
    pub(super) canvas: &'a mut Canvas,
    pub(super) scratch: &'a mut Accumulator,
    pub(super) text: &'a TextWriter,
    pub(super) tempo: Tempo,
    /// The layer's rectangle on the frame.
    pub(super) rectangle: ScreenRect,
    /// How much of the layer shows, and of what it shows inside its frame
    /// and title.
    pub(super) opacity: (f32, f32),
    /// What the card counts now, if it counts.
    pub(super) counts: Option<Counts>,
    /// The widest writing of the film's cards.
    pub(super) widest: Widest,
    /// The colour every text turns to, and how far, from 0 to 1.
    pub(super) tint: (Rgb, f32),
    /// The box on the layer of the term once its reduction has finished.
    pub(super) finished: Option<PictureBox>,
    /// The grey the words of the counts are written in.
    pub(super) plain: Rgb,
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

/// Writes the texts of `card` in `lettering` as they are at `local`, from
/// the start of the shot: under its term, the title, the example, its
/// words apart and in the caption, which slide as the result lands so that
/// the whole caption ends in the middle, the `=` and the counts in the
/// corner; over it, the result, moving from over the term to the end of
/// the caption.
pub(super) fn write_texts(card: &Card, local: Seconds, lettering: Lettering, writing: Writing<'_>) {
    let Writing {
        canvas,
        scratch,
        text,
        tempo,
        rectangle,
        opacity,
        counts,
        widest,
        tint,
        finished,
        plain,
    } = writing;
    let (opacity, inside) = (opacity.0, opacity.0 * opacity.1);
    let tinted = |colour: Rgb| colour.blended(tint.0, tint.1);
    let (width, height) = (rectangle.width, rectangle.height);
    let layout = Layout::new(card, (width, height), widest);
    let lines = &layout.lines;
    let at = |(left, top): (f64, f64)| (rectangle.left + left, rectangle.top + top);
    let fade = |from: Seconds| progress(local, from, tempo.short, tempo.easing) as f32;
    let moved = |from: Seconds| progress(local, from, tempo.long, tempo.easing);
    let Some(beats) = card.example else {
        if let (Lettering::Under, Some((title, from))) = (lettering, &card.title) {
            let parts = [(title.as_str(), tinted(Rgb::WHITE))];
            let place = at(layout.title_at());
            text.write_scaled(
                (canvas, scratch),
                &parts,
                place,
                layout.title,
                fade(*from) * opacity,
            );
        }
        return;
    };
    let landed = card.result.as_ref().map_or(0.0, |outcome| moved(outcome.lands));
    let in_caption = |left: f64, down: f64| layout.in_caption(left, down, height, landed);
    if lettering == Lettering::Over {
        if let (Some(outcome), Some(result)) = (&card.result, &lines.result) {
            // The words move and shrink from over the term to their place
            // at the end of the caption, fading in as they set off, over
            // everything else on the card.
            let over = finished.unwrap_or_else(|| {
                let (top, bottom) = (layout.top, height - layout.bottom);
                PictureBox { left: 0.0, top, right: width, bottom }
            });
            let (place, scale, shown) = layout
                .result_shown(over, height, (outcome.lands, tempo), local)
                .expect("a result is laid");
            let colour = tinted(outcome.colour);
            write_laid((canvas, scratch, text), result, at(place), scale, (colour, shown * inside));
        }
        return;
    }
    if let Some((title, from)) = &card.title {
        let parts = [(title.as_str(), tinted(Rgb::WHITE))];
        let place = at(layout.title_at());
        text.write_scaled((canvas, scratch), &parts, place, layout.title, fade(*from) * opacity);
    }
    let shown = fade(beats.appears) * inside;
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
    if let Some(now) = counts {
        // The counts stand in the card's top right corner once everything
        // has turned white, their words still as the numbers grow: the
        // steps, and below them the bits of the term the steps reach, each
        // its number in white and its words in grey, the numbers ending at
        // one column.
        let shown = fade(beats.whitens) * inside * lines.counting as f32;
        let written = now.written();
        let columns = Columns::of(&written);
        for (line, count) in written.iter().enumerate().filter(|_| lines.counts.is_some()) {
            let parts = count.parts(plain);
            let parts: Vec<(&str, Rgb)> =
                parts.iter().map(|(words, colour)| (words.as_str(), tinted(*colour))).collect();
            let place = at(layout.count_at(columns, count, line));
            text.write_scaled((canvas, scratch), &parts, place, layout.count, shown);
        }
    }
    if card.result.is_some() {
        // The `=` fades in with the result, after the example.
        let equals = at(in_caption(lines.example.width + 1.0, 1.0));
        let parts = [("=", tinted(Rgb::WHITE))];
        let shown = landed as f32 * inside;
        text.write_scaled((canvas, scratch), &parts, equals, layout.caption, shown);
    }
}

/// The box on the layer of the term of each part of `card`'s example once
/// it has risen, over its words in the middle of the room, among cards
/// whose writing is at most `widest`: its own lines, `own`, drawn at the
/// scales `mapping` draws the whole term at, grown or shrunk alike to take
/// as much of the room as it may, but no pixel of the picture larger than
/// the largest a camera draws.
pub(super) fn risen_boxes(
    (card, widest): (&Card, Widest),
    (width, height): (f64, f64),
    own: &[Option<PictureBox>],
    mapping: Mapping,
) -> Vec<Option<PictureBox>> {
    let layout = Layout::new(card, (width, height), widest);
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
/// along the bottom, in a rectangle `width` × `height`, among cards whose
/// writing is at most `widest`.
pub(super) fn word_boxes(
    (card, widest): (&Card, Widest),
    (width, height): (f64, f64),
) -> Vec<PictureBox> {
    let layout = Layout::new(card, (width, height), widest);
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
/// that stands for its argument, or the one that stands for the function,
/// which is the component applied to every argument before the first that
/// words stand for. Each part is a closed term. None for the base that
/// joins them: the applications of the function to the rest of the
/// arguments, and whatever no words stand for.
pub(super) fn said_parts(tree: &Tree, arguments: Option<u32>, said: &[Said]) -> Vec<Option<usize>> {
    let places = tree.places();
    let mut parts = vec![None; places.len()];
    // The applications along the spine, from the outermost, and their
    // arguments.
    let mut at = Position::ROOT;
    let mut spine = Vec::new();
    while let Shape::App { argument } = tree.place(at).shape
        && arguments.is_none_or(|arguments| spine.len() < arguments as usize)
    {
        spine.push((at, argument));
        at = at.next();
    }
    spine.reverse();
    let fill = |parts: &mut [Option<usize>], from: Position, part: usize| {
        parts[from.index()..tree.place(from).end.index()].fill(Some(part));
    };
    // The function: the application whose argument is the first that
    // words stand for, its function; or the whole term if none is.
    let first = said
        .iter()
        .filter_map(|words| match words.stands_for {
            StandsFor::Argument(number) => Some(number),
            StandsFor::Function => None,
        })
        .filter(|&number| number as usize <= spine.len())
        .min();
    if let Some(function) = said.iter().position(|said| said.stands_for == StandsFor::Function) {
        let head = first.map_or(Position::ROOT, |number| spine[number as usize - 1].0.next());
        fill(&mut parts, head, function);
    }
    for (index, words) in said.iter().enumerate() {
        if let StandsFor::Argument(number) = words.stands_for
            && let Some(&(_, argument)) = spine.get(number as usize - 1)
        {
            fill(&mut parts, argument, index);
        }
    }
    parts
}

/// The box of each part of `tree`, `parts` saying which position is in
/// which: the lines drawn for its positions, which are the part's diagram
/// as it is drawn on its own. What the applications around it lengthen its
/// root by is theirs, and left out.
pub(super) fn said_boxes(
    tree: &Tree,
    parts: &[Option<usize>],
    count: usize,
) -> Vec<Option<PictureBox>> {
    let mut boxes: Vec<Option<PictureBox>> = vec![None; count];
    for stroke in tree.strokes() {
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

/// The time of its own that `card` shows at `local`, from the start of the
/// shot, and how much of what it shows inside its frame but its title
/// shows, from 0 to 1. A card that replays shows, from when it starts
/// replaying, its own time from its example's appearance to its first move
/// over and over, each time fading in from black over the tempo's short
/// time at the start and out to black at the end; and, the short time
/// before, it fades out what it shows. It depends on `local` alone.
pub(super) fn replayed(card: &Card, local: Seconds, tempo: Tempo) -> (Seconds, f32) {
    let Some(replay) = card.replay else {
        return (local, 1.0);
    };
    let length = replay.to.get() - replay.from.get();
    let fade = |at: f64, from: f64| {
        let (at, from) = (Seconds::new(at.max(0.0)), Seconds::new(from.max(0.0)));
        at.zip(from).map_or(0.0, |(at, from)| progress(at, from, tempo.short, tempo.easing))
    };
    if local < replay.at {
        let out = fade(local.get(), replay.at.get() - tempo.short.get());
        return (local, (1.0 - out) as f32);
    }
    let into = (local.get() - replay.at.get()).rem_euclid(length);
    let shown = Seconds::new(replay.from.get() + into).expect("a time inside the card's own");
    let inside = fade(into, 0.0) * (1.0 - fade(into, length - tempo.short.get()));
    (shown, inside as f32)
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

/// The first state's lines, `inks`, one for each position, `parts` saying
/// which position is in which part, cut into the pieces the parts are drawn
/// with, the roots they are lengthened or shortened by, and the base that
/// joins them.
#[derive(Clone, Debug, Default)]
pub(super) struct Assembly {
    /// The lines of each part as it is drawn on its own, but for its root:
    /// its positions' lines, the line down of its root cut at the foot of
    /// its own lines, `own`, or at the link it meets if that is higher.
    pub(super) pieces: Vec<Vec<Ink>>,
    /// The root of each part whose line the term lengthens or shortens.
    pub(super) roots: Vec<Option<Root>>,
    /// The rest, in white: the links of the applications that join the
    /// parts, each whole, with the line down from its left end to the next
    /// link or to the root of the term, and the lines of every position in
    /// no part.
    pub(super) base: Vec<Ink>,
}

/// The root of a part, in its colour: its line down from the foot of its
/// own lines, `from`, to the top edge of the line of the base across that
/// it meets, `to`, the link of the application it is the function or the
/// argument of. Below the foot if the term lengthens the line, the root
/// stretching down to the link as the parts gather; above it if the part
/// reaches as deep as the link, its last unit going as the part rises, so
/// that no line of a part covers a link.
#[derive(Clone, Copy, Debug)]
pub(super) struct Root {
    /// The middle of its column.
    pub(super) column: f64,
    /// Where it starts: the foot of the part's own lines.
    pub(super) from: f64,
    /// Where it ends: the top edge of the link.
    pub(super) to: f64,
    /// Its colour, opacity and emphasis.
    pub(super) ink: Ink,
}

impl Root {
    /// Whether it stretches down, rather than going.
    pub(super) fn stretches(&self) -> bool {
        self.to > self.from
    }

    /// The line `amount` of the way, from 0 to 1: from nothing at the foot
    /// to the link if it stretches; from the link to the foot, shrinking
    /// to nothing at the link, if it goes.
    pub(super) fn at(&self, amount: f64) -> Ink {
        let reached = mix(self.from, self.to, amount);
        let (top, bottom) =
            if self.stretches() { (self.from, reached) } else { (self.to, reached) };
        let segment = Segment::Down { column: self.column, top, bottom };
        Ink::resting(segment, self.ink.colour, self.ink.opacity, self.ink.emphasised)
    }
}

/// Cuts `inks` into the pieces, their roots and the base, as [`Assembly`]
/// says.
pub(super) fn assembled(
    inks: &[Ink],
    parts: &[Option<usize>],
    own: &[Option<PictureBox>],
) -> Assembly {
    let mut assembly = Assembly {
        pieces: vec![Vec::new(); own.len()],
        roots: vec![None; own.len()],
        base: Vec::new(),
    };
    let white = |segment: Segment, ink: &Ink| Ink::resting(segment, Rgb::WHITE, ink.opacity, false);
    let mut cut = Vec::new();
    for (ink, part) in inks.iter().zip(parts) {
        match part.and_then(|part| Some((part, own.get(part).copied().flatten()?))) {
            Some((part, own)) => cut.push((ink, part, own)),
            None => assembly.base.push(white(ink.segment(), ink)),
        }
    }
    let across: Vec<PictureBox> = assembly
        .base
        .iter()
        .map(Ink::segment)
        .filter(|segment| !segment.is_down())
        .map(Segment::rectangle)
        .collect();
    for (ink, part, own) in cut {
        let segment = ink.segment();
        let drawn = |segment| Ink::resting(segment, ink.colour, ink.opacity, ink.emphasised);
        let Segment::Down { column, top, bottom } = segment else {
            assembly.pieces[part].push(drawn(segment));
            continue;
        };
        // The part's own line, to the foot of its own lines or to the first
        // line of the base across it meets, whichever is higher; its root
        // between the two; and the base's from the line across down.
        let foot = own.bottom.clamp(top, bottom);
        let met = across
            .iter()
            .filter(|line| line.left < column + 0.5 && column - 0.5 < line.right)
            .filter(|line| line.bottom >= foot && line.top < bottom)
            .map(|line| line.top)
            .fold(bottom, f64::min)
            .max(top);
        let end = foot.min(met);
        if end > top {
            assembly.pieces[part].push(drawn(Segment::Down { column, top, bottom: end }));
        }
        if met != foot {
            assembly.roots[part] = Some(Root { column, from: foot, to: met, ink: drawn(segment) });
        }
        if bottom > met {
            assembly.base.push(white(Segment::Down { column, top: met, bottom }, ink));
        }
    }
    assembly
}

/// Draws the first state's lines, `inks`, one for each position, part by
/// part as the example's beats place them at `local`: the piece of each
/// part, drawn as it is on its own, as it rises from its words, `words`, to
/// its box over them, `risen`, growing and fading in; and as the words
/// gather, moving and growing or shrinking to its place in the term that
/// `mapping` draws, its root stretching down to the link it meets, onto the
/// base, which fades in where it stays, under the pieces.
pub(super) fn draw_parts(
    (beats, tempo): (Beats, Tempo),
    (inks, parts, own): (&[Ink], &[Option<usize>], &[Option<PictureBox>]),
    (mapping, risen, words): (Mapping, &[Option<PictureBox>], &[PictureBox]),
    local: Seconds,
    accumulator: &mut Accumulator,
) {
    let gathered = progress(local, beats.gathers, tempo.long, tempo.easing);
    let Assembly { pieces, roots, mut base } = assembled(inks, parts, own);
    for ink in &mut base {
        ink.opacity *= gathered as f32;
    }
    paint(&base, mapping, accumulator);
    let rising = progress(local, beats.rises, tempo.long, tempo.easing);
    if rising <= 0.0 {
        return;
    }
    for (index, ((whole, mut part), root)) in own.iter().zip(pieces).zip(roots).enumerate() {
        let (Some(whole), Some(Some(to))) = (*whole, risen.get(index).copied()) else {
            continue;
        };
        let from = words.get(index).map_or(to, |&words| rising_box(words, to, rising));
        // The root stretches from the foot of the piece's own lines as the
        // pieces gather, and reaches its link as they land; or its last
        // unit, which the link's row takes, goes as the piece rises.
        if let Some(root) = root {
            part.push(root.at(if root.stretches() { gathered } else { rising }));
        }
        for ink in &mut part {
            ink.opacity *= rising as f32;
        }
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
    use crate::storyboard::{Outcome, Replay};

    fn said(text: &str, stands_for: StandsFor) -> Said {
        Said { text: text.into(), stands_for, colour: Rgb::grey(0.5) }
    }

    #[test]
    fn the_words_of_an_example_stand_for_closed_parts_joined_by_the_rest() {
        let mut store = TermStore::new();
        // A component `λa b. a`, bound as a definition, applied to two
        // arguments.
        let term = parse("(λk. k) (λa b. a) (λx. x) (λy z. z)", &mut store).unwrap();
        let mut layouter = Layouter::new(Style::Standard);
        let tree = Tree::new(&mut layouter, &store, term, TreeLimit::DEFAULT).unwrap();
        let said = [
            said("x", StandsFor::Argument(1)),
            said("plus", StandsFor::Function),
            said("y", StandsFor::Argument(2)),
        ];
        let parts = said_parts(&tree, Some(2), &said);
        // The two applications to the arguments join the parts; then the
        // function, the application of `λk. k` to the definition, and the
        // first argument `λx. x` and the second `λy z. z`.
        assert_eq!(parts.len(), 13);
        assert_eq!(&parts[..2], [None; 2]);
        assert_eq!(&parts[2..8], [Some(1); 6]);
        assert_eq!(&parts[8..10], [Some(0); 2]);
        assert_eq!(&parts[10..], [Some(2); 3]);
        // With no words for the function, it joins the rest.
        let parts = said_parts(&tree, Some(2), &said[..1]);
        assert_eq!(parts.iter().filter(|part| part.is_some()).count(), 2);
        // The function is applied to every argument before the first that
        // words stand for: with words for the second alone, to the first.
        let parts = said_parts(&tree, Some(2), &said[1..]);
        assert_eq!(&parts[..1], [None]);
        assert_eq!(&parts[1..10], [Some(0); 9]);
        assert_eq!(&parts[10..], [Some(1); 3]);
        // Not knowing how many arguments there are, every one along the
        // spine is taken for one: the definition is the first, and the
        // function `λk. k` alone.
        let parts = said_parts(&tree, None, &said);
        assert_eq!(&parts[..3], [None; 3]);
        assert_eq!(&parts[3..5], [Some(1); 2]);
        assert_eq!(&parts[5..8], [Some(0); 3]);
        assert_eq!(&parts[8..10], [Some(2); 2]);
        assert_eq!(&parts[10..], [None; 3]);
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
    fn a_card_keeps_its_caption_title_and_words_inside_it() {
        let card = Card {
            title: Some(("floating-point addition".into(), Seconds::ZERO)),
            example: Some(beats()),
            said: vec![
                said("1.5", StandsFor::Argument(2)),
                said("+", StandsFor::Function),
                said("2.25", StandsFor::Argument(3)),
            ],
            result: Some(Outcome {
                text: "3.75".into(),
                colour: Rgb::WHITE,
                turns: Seconds::ZERO,
                unfolds: None,
                lands: Seconds::ZERO,
            }),
            replay: None,
        };
        for size in [(1824.0, 474.0), (400.0, 200.0)] {
            let widest = Widest::of([(&card, Some(Counts { steps: 601, bits: 2_000 }))]);
            let layout = Layout::new(&card, size, widest);
            let (left, top) = layout.caption_at(size.1, 1.0);
            let caption = "1.5 + 2.25 = 3.75".chars().count() as f64 * GLYPH * layout.caption;
            assert!((layout.lines.caption().0 * GLYPH * layout.caption - caption).abs() < 1e-9);
            assert!(left >= 0.0 && left + caption <= size.0);
            assert!(top >= size.1 - layout.bottom && top + GLYPH * layout.caption <= size.1);
            assert!(layout.top + layout.bottom < size.1);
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
            said: vec![said("x", StandsFor::Argument(1)), said("f", StandsFor::Function)],
            ..Card::default()
        };
        let size = (1824.0, 474.0);
        let layout = Layout::new(&card, size, Widest::default());
        let own = [
            Some(PictureBox { left: 0.0, top: 0.0, right: 10.0, bottom: 4.0 }),
            Some(PictureBox { left: 0.0, top: 0.0, right: 4000.0, bottom: 30.0 }),
        ];
        let mapping = Mapping { left: 0.0, top: 0.0, across: 0.4, down: 2.0 };
        let risen = risen_boxes((&card, Widest::default()), size, &own, mapping);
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
    fn a_result_fades_in_as_it_sets_off_and_moves_whole_from_over_the_term_to_the_caption() {
        let card = Card {
            title: Some(("binary addition".into(), Seconds::ZERO)),
            example: Some(beats()),
            said: vec![
                said("2048", StandsFor::Argument(1)),
                said("+", StandsFor::Function),
                said("2056", StandsFor::Argument(2)),
            ],
            result: Some(Outcome {
                text: "4104".into(),
                colour: Rgb::WHITE,
                turns: Seconds::ZERO,
                unfolds: None,
                lands: Seconds::ZERO,
            }),
            replay: None,
        };
        let size = (1824.0, 474.0);
        let layout = Layout::new(&card, size, Widest::default());
        let over = PictureBox { left: 600.0, top: 150.0, right: 1200.0, bottom: 300.0 };
        let result = layout.lines.result.as_ref().unwrap();
        let tempo = Tempo::DEFAULT;
        let lands = Seconds::new(10.0).unwrap();
        let shown = |after: f64| {
            let local = Seconds::new(lands.get() + after * tempo.long.get()).unwrap();
            layout.result_shown(over, size.1, (lands, tempo), local).unwrap()
        };
        let middle = |(left, top): (f64, f64), scale: f64| {
            (left + GLYPH * scale * result.width / 2.0, top + GLYPH * scale * result.height / 2.0)
        };
        // As it lands: large, on the middle of the term, no larger than
        // the example, and not yet seen; before, the same.
        let (place, large, seen) = shown(0.0);
        assert!(large > layout.caption && large <= layout.example);
        let from = middle(place, large);
        assert!((from.0 - 900.0).abs() < 1e-9 && (from.1 - 225.0).abs() < 1e-9);
        assert_eq!(seen, 0.0);
        assert_eq!(shown(-0.5), (place, large, seen));
        // Seen whole once the tempo's short time has gone, still near the
        // middle of the term, so that it goes on its way over it.
        let short = tempo.short.get() / tempo.long.get();
        assert!(shown(short / 2.0).2 > 0.0 && shown(short / 2.0).2 < 1.0);
        assert_eq!(shown(short).2, 1.0);
        // Half way through its time: half way there on the straight line,
        // and half way to the caption's scale by ratio, on the tempo's
        // easing, which is half way at half time.
        let end = layout.in_caption(layout.lines.example.width + 3.0, result.height, size.1, 1.0);
        let to = middle(end, layout.caption);
        let (place, scale, seen) = shown(0.5);
        let half = middle(place, scale);
        assert!((half.0 - (from.0 + to.0) / 2.0).abs() < 1e-9);
        assert!((half.1 - (from.1 + to.1) / 2.0).abs() < 1e-9);
        assert!((scale - (large * layout.caption).sqrt()).abs() < 1e-9);
        assert_eq!(seen, 1.0);
        // At the end of its time: in its place after the `=`, at the
        // caption's scale, whole; and there after.
        let (place, scale, seen) = shown(1.0);
        assert!((place.0 - end.0).abs() < 1e-9 && (place.1 - end.1).abs() < 1e-9);
        assert!((scale - layout.caption).abs() < 1e-9);
        assert_eq!(seen, 1.0);
        assert_eq!(shown(3.0), (place, scale, seen));
    }

    /// The storyboard of the film.
    fn stories() -> crate::storyboard::Storyboard {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("storyboards/stories.film");
        crate::storyboard::read(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    #[test]
    fn the_counts_stand_in_the_card_s_top_right_corner_the_title_at_its_left_above_the_term() {
        // The film's cards, large and in the grid: a cell of one row of
        // two, and of the grid of four by four, on a frame 1920 × 1080.
        let storyboard = stories();
        let mut cards = 0;
        let film = Widest::of(
            storyboard
                .layers
                .iter()
                .filter_map(|layer| layer.card.as_ref())
                .map(|card| (card, Some(Counts { steps: 4_926, bits: 3_700_000 }))),
        );
        for card in storyboard.layers.iter().filter_map(|layer| layer.card.as_ref()) {
            if card.example.is_none() {
                continue;
            }
            cards += 1;
            for size in [(1848.0, 440.0), (444.0, 208.0)] {
                // The film's longest title with counts of the most steps
                // and bits of any card, of a few, and of more; a longer
                // title; and no counts.
                for widest in [
                    film,
                    Widest { counts: Some(Counts { steps: 3, bits: 13 }.across()), ..film },
                    Widest { counts: Some(30), ..film },
                    Widest { title: 40, ..film },
                    Widest { counts: None, ..film },
                ] {
                    let layout = Layout::new(card, size, widest);
                    let unit = GLYPH * layout.count;
                    let named = format!("{:?} at {size:?} among {widest:?}", card.title);
                    // Each as large as a line of its own fits the card's
                    // height, unless the longest title and the widest
                    // counts would not then fit side by side, when both
                    // are shrunk alike.
                    let (title_high, counts_high) =
                        (size.1 / (GLYPH * TITLE_ROWS), size.1 / (GLYPH * CAPTION_ROWS));
                    let shrunk = layout.title / title_high;
                    assert!(shrunk > 0.0 && shrunk <= 1.0, "{named}");
                    assert!((layout.count - counts_high * shrunk).abs() < 1e-9, "{named}");
                    // The title at its left, as far from the left and top
                    // edges as the counts from the right and top.
                    let margin = layout.title_top();
                    assert_eq!(layout.title_at(), (margin, margin), "{named}");
                    let longest = margin + GLYPH * layout.title * widest.title as f64;
                    let room = size.0 - margin;
                    let Some(across) = widest.counts else {
                        assert!(shrunk == 1.0 || longest <= room + 1e-9, "{named}");
                        continue;
                    };
                    // The longest title a character of the widest counts
                    // clear of them, and only as small as that needs.
                    let counts_left = room - across as f64 * unit;
                    assert!(longest + unit <= counts_left + 1e-6, "{named}");
                    assert!(shrunk == 1.0 || longest + unit >= counts_left - 0.1 * unit, "{named}");
                    // The steps, then the bits, half a line below them,
                    // the end of the steps and the top of them as far from
                    // the card's edges as the title from the top; the
                    // numbers ending at one column, and the bits' words,
                    // a character shorter, a character short of the end.
                    let written = Counts { steps: 4_926, bits: 3_700_000 }.written();
                    let columns = Columns::of(&written);
                    let [counted, bits] = written;
                    assert_eq!(counted, Count::steps(4_926), "{named}");
                    let (left, top) = layout.count_at(columns, &counted, 0);
                    let (bits_left, bits_top) = layout.count_at(columns, &bits, 1);
                    let right = |left: f64, count: &Count| left + count.length() as f64 * unit;
                    let number = |left: f64, count: &Count| {
                        left + count.number.chars().count() as f64 * unit
                    };
                    assert!((right(left, &counted) - room).abs() < 1e-9, "{named}");
                    assert!((right(bits_left, &bits) + unit - room).abs() < 1e-9, "{named}");
                    assert!((number(left, &counted) - number(bits_left, &bits)).abs() < 1e-9);
                    assert!((top - margin).abs() < 1e-9, "{named}");
                    assert!((bits_top - top - 1.5 * unit).abs() < 1e-9, "{named}");
                    let bottom = bits_top + unit;
                    // The term's room below them, as far as below the
                    // title.
                    let gap = GLYPH * layout.title * TITLE_MARGIN;
                    assert!(layout.top >= bottom + gap - 1e-9, "{named}");
                    assert!(layout.top >= margin + GLYPH * layout.title + gap - 1e-9, "{named}");
                    // The caption in the middle, and inside the card.
                    let (across, down) = layout.lines.caption();
                    for (landed, across) in [(0.0, layout.lines.example.width), (1.0, across)] {
                        let caption = layout.caption_at(size.1, landed);
                        let caption_right = caption.0 + across * GLYPH * layout.caption;
                        assert!((caption.0 + caption_right - size.0).abs() < 1e-9, "{named}");
                        assert!(caption.1 + down * GLYPH * layout.caption <= size.1, "{named}");
                    }
                }
            }
        }
        assert_eq!(cards, 8);
    }

    #[test]
    fn a_card_that_writes_less_of_its_counts_writes_its_title_larger_up_to_the_largest_that_fits() {
        let storyboard = stories();
        let cards: Vec<&Card> =
            storyboard.layers.iter().filter_map(|layer| layer.card.as_ref()).collect();
        let film = Widest::of(
            cards.iter().map(|&card| (card, Some(Counts { steps: 4_926, bits: 3_700_000 }))),
        );
        let size = (444.0, 250.0);
        for &card in &cards {
            let shares = [1.0, 0.75, 0.5, 0.25, 0.0];
            let layouts: Vec<Layout> =
                shares.iter().map(|&share| Layout::new(card, size, film.counting(share))).collect();
            // Never smaller as the counts go.
            for pair in layouts.windows(2) {
                assert!(pair[1].title >= pair[0].title - 1e-12);
            }
            // With none, the longest title as large as fits the card's
            // width between its margins, or its height's share.
            let none = &layouts[4];
            assert!(none.lines.counts.is_none());
            let title_high = size.1 / (GLYPH * TITLE_ROWS);
            let across = (size.0 - 2.0 * none.title_top()) / (GLYPH * film.title as f64);
            assert!((none.title - title_high.min(across)).abs() < 1e-9, "{:?}", card.title);
            assert!(none.title > layouts[0].title, "{:?}", card.title);
            // The term's room just below the title, the counts' room given
            // up.
            let below = none.title_top() + GLYPH * none.title * (1.0 + TITLE_MARGIN);
            assert!((none.top - below).abs() < 1e-9, "{:?}", card.title);
        }
    }

    /// Every card of the film with the counts its reduction reaches at
    /// the most.
    fn cards_and_most_counts() -> Vec<(Card, Counts)> {
        use lambda_library::StandardLibrary;

        use super::super::layer::Slot;
        use crate::source::exhibit::exhibit;
        use crate::storyboard::SourceSpec;

        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let mut cards = Vec::new();
        for layer in &stories().layers {
            let (Some(card), SourceSpec::Exhibit { name, engine }) = (&layer.card, &layer.source)
            else {
                continue;
            };
            let applied = exhibit(name).unwrap().linked(&components, &mut library);
            let reduced = super::super::reduction(library.store().clone(), applied.term, *engine);
            let mut slot = Slot::new(reduced.unwrap(), (None, None, None), TreeLimit::DEFAULT);
            let steps = slot.reduction.total().unwrap();
            slot.reduction.reach(steps).unwrap();
            let bits = (0..=steps).map(|state| slot.bits_of(state)).max().unwrap();
            cards.push((card.clone(), Counts { steps, bits }));
        }
        cards
    }

    #[test]
    fn cards_of_one_size_write_their_titles_at_one_scale_and_their_counts_at_another() {
        let cards = cards_and_most_counts();
        assert_eq!(cards.len(), 8);
        let widest = Widest::of(cards.iter().map(|(card, most)| (card, Some(*most))));
        // The large card, and a cell of the grid.
        for size in [(1848.0, 440.0), (444.0, 208.0)] {
            let laid: Vec<Layout> =
                cards.iter().map(|(card, _)| Layout::new(card, size, widest)).collect();
            for (layout, (card, most)) in laid.iter().zip(&cards) {
                let named = format!("{:?} at {size:?} counting {most:?}", card.title);
                assert_eq!(layout.title, laid[0].title, "{named}");
                assert_eq!(layout.count, laid[0].count, "{named}");
                let margin = layout.title_top();
                assert_eq!(layout.title_at(), (margin, margin), "{named}");
            }
        }
        // On the large card, as large as a line of each fits its height.
        let large = Layout::new(&cards[0].0, (1848.0, 440.0), widest);
        assert!((large.title - 440.0 / (GLYPH * TITLE_ROWS)).abs() < 1e-9);
        assert!((large.count - 440.0 / (GLYPH * CAPTION_ROWS)).abs() < 1e-9);
    }

    #[test]
    fn every_card_s_texts_are_laid_out_by_the_one_rule_from_its_words_alone() {
        // A card's title, example, result and counts say where its texts
        // go, and nothing else of it does: each of the film's cards is laid
        // out as a card of its words alone.
        let storyboard = stories();
        let mut cards = 0;
        for card in storyboard.layers.iter().filter_map(|layer| layer.card.as_ref()) {
            let words = Card {
                title: card.title.clone(),
                example: card.example,
                said: card.said.clone(),
                result: card.result.clone(),
                ..Card::default()
            };
            for size in [(1848.0, 440.0), (444.0, 208.0)] {
                let film = Widest { title: 25, counts: Some(19), ..Widest::default() };
                for widest in [Widest::default(), film] {
                    let laid = |card: &Card| format!("{:?}", Layout::new(card, size, widest));
                    assert_eq!(laid(card), laid(&words), "{:?} at {size:?}", card.title);
                }
            }
            cards += 1;
        }
        assert_eq!(cards, 8);
    }

    #[test]
    fn a_card_counts_the_bits_of_its_first_and_last_term_as_their_encodings_are_long() {
        use lambda_library::StandardLibrary;
        use lambda_syntax::blc::encode;

        use super::super::layer::Slot;
        use crate::source::exhibit::exhibit;
        use crate::storyboard::SourceSpec;

        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let storyboard = stories();
        let mut cards = 0;
        for layer in &storyboard.layers {
            let (Some(_), SourceSpec::Exhibit { name, engine }) = (&layer.card, &layer.source)
            else {
                continue;
            };
            let applied = exhibit(name).unwrap().linked(&components, &mut library);
            let reduced = super::super::reduction(library.store().clone(), applied.term, *engine);
            let mut slot = Slot::new(reduced.unwrap(), (None, None, None), TreeLimit::DEFAULT);
            let total = slot.reduction.total().unwrap();
            slot.reduction.reach(total).unwrap();
            for state in [0, total] {
                let term = slot.reduction.state(state);
                let encoded = encode(slot.reduction.store(), term).len() as u64;
                assert_eq!(slot.bits_of(state), encoded, "{name} at {state}");
            }
            cards += 1;
        }
        assert_eq!(cards, 8);
    }

    /// The pixels `inks` cover, each a unit square by its top left.
    fn pixels(inks: &[Ink]) -> std::collections::BTreeSet<(i64, i64)> {
        let mut covered = std::collections::BTreeSet::new();
        for ink in inks {
            let line = ink.segment().rectangle();
            let (left, right) = (line.left.round() as i64, line.right.round() as i64);
            let (top, bottom) = (line.top.round() as i64, line.bottom.round() as i64);
            for column in left..right {
                for row in top..bottom {
                    covered.insert((column, row));
                }
            }
        }
        covered
    }

    #[test]
    fn the_pieces_are_drawn_as_on_their_own_and_join_on_white_links_on_every_card() {
        use lambda_library::StandardLibrary;

        use crate::motion::node_segments;
        use crate::source::exhibit::exhibit;
        use crate::storyboard::SourceSpec;

        let storyboard = stories();
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let mut layouter = Layouter::new(Style::Standard);
        let mut cards = 0;
        for layer in &storyboard.layers {
            let (Some(card), SourceSpec::Exhibit { name, .. }) = (&layer.card, &layer.source)
            else {
                continue;
            };
            let applied = exhibit(name).unwrap().linked(&components, &mut library);
            let store = library.store();
            let tree = Tree::new(&mut layouter, store, applied.term, TreeLimit::DEFAULT).unwrap();
            let parts = said_parts(&tree, Some(applied.arguments), &card.said);
            let own = said_boxes(&tree, &parts, card.said.len());
            let inks: Vec<Ink> = node_segments(&tree)
                .into_iter()
                .map(|segment| Ink::resting(segment, Rgb::grey(0.5), 1.0, false))
                .collect();
            let Assembly { pieces, roots, base } = assembled(&inks, &parts, &own);
            let links: Vec<PictureBox> = base
                .iter()
                .map(Ink::segment)
                .filter(|segment| !segment.is_down())
                .map(Segment::rectangle)
                .collect();
            for (index, piece) in pieces.iter().enumerate() {
                // Every part said is drawn as it is on its own: the lines of
                // the part's term laid out alone, moved to its place.
                let first = parts.iter().position(|&part| part == Some(index)).unwrap();
                let term = tree.places()[first].term;
                let alone = Tree::new(&mut layouter, store, term, TreeLimit::DEFAULT).unwrap();
                let own = own[index].unwrap();
                let standalone = node_segments(&alone);
                let whole = standalone
                    .iter()
                    .map(|segment| segment.rectangle())
                    .reduce(PictureBox::union)
                    .unwrap();
                let shift = (own.left - whole.left, own.top - whole.top);
                let alone: Vec<Ink> = standalone
                    .iter()
                    .map(|segment| match *segment {
                        Segment::Down { column, top, bottom } => Segment::Down {
                            column: column + shift.0,
                            top: top + shift.1,
                            bottom: bottom + shift.1,
                        },
                        Segment::Across { row, left, right } => Segment::Across {
                            row: row + shift.1,
                            left: left + shift.0,
                            right: right + shift.0,
                        },
                    })
                    .map(|segment| Ink::resting(segment, Rgb::grey(0.5), 1.0, false))
                    .collect();
                // As it starts to rise, its root has not moved.
                let started: Vec<Ink> =
                    piece.iter().copied().chain(roots[index].map(|root| root.at(0.0))).collect();
                assert!(pixels(&started) == pixels(&alone), "{name}: part {index}");
                // Its root, if the term lengthens or shortens it, from the
                // foot of its own lines to the top edge of a link, in its
                // colour.
                if let Some(root) = roots[index] {
                    assert!((root.from - own.bottom).abs() < 1e-9, "{name}: part {index}");
                    assert!(
                        links.iter().any(|link| (link.top - root.to).abs() < 1e-9
                            && link.left < root.column
                            && root.column < link.right),
                        "{name}: part {index}'s root ends on a link"
                    );
                    assert_eq!(root.ink.colour, Rgb::grey(0.5), "{name}");
                }
            }
            // The base is white, and only links with the lines down from
            // their left ends: every line down starts on a link; and every
            // link is whole.
            assert!(base.iter().all(|ink| ink.colour == Rgb::WHITE), "{name}");
            for ink in &base {
                match ink.segment() {
                    Segment::Down { column, top, .. } => assert!(
                        links.iter().any(|link| link.top <= top
                            && top <= link.bottom
                            && link.left - 1.0 < column
                            && column < link.right + 1.0),
                        "{name}: a white line down from {top} in column {column} reaches up"
                    ),
                    across @ Segment::Across { .. } => assert!(
                        inks.iter().any(|ink| ink.segment() == across),
                        "{name}: a link is cut short"
                    ),
                }
            }
            // No pixel of a piece or its root is one of the base, as the
            // pieces gather, the parts having risen, and at rest; and at
            // rest all together they are the term's pixels, no more and no
            // less.
            let base_pixels = pixels(&base);
            let at = |gathered: f64| {
                let own: Vec<Ink> = pieces
                    .iter()
                    .flatten()
                    .copied()
                    .chain(
                        roots
                            .iter()
                            .flatten()
                            .map(|root| root.at(if root.stretches() { gathered } else { 1.0 })),
                    )
                    .collect();
                pixels(&own)
            };
            for gathered in [0.0, 0.25, 0.5, 0.75, 1.0] {
                assert!(at(gathered).is_disjoint(&base_pixels), "{name}: a piece covers a link");
            }
            let own_pixels = at(1.0);
            let all: std::collections::BTreeSet<_> =
                own_pixels.union(&base_pixels).copied().collect();
            assert!(all == pixels(&inks), "{name}: the assembled term is the term");
            // The base joins them: the applications to the arguments said,
            // at least.
            let said = card.said.iter().filter(|said| said.stands_for != StandsFor::Function);
            assert!(links.len() >= said.count(), "{name}");
            cards += 1;
        }
        assert_eq!(cards, 8);
    }

    #[test]
    fn the_title_stands_as_far_from_the_top_edge_as_the_caption_from_the_bottom() {
        let storyboard = stories();
        let mut cards = 0;
        for card in storyboard.layers.iter().filter_map(|layer| layer.card.as_ref()) {
            if card.example.is_none() {
                continue;
            }
            cards += 1;
            for size in [(1848.0, 440.0), (444.0, 208.0)] {
                let widest = Widest { title: 25, counts: Some(19), ..Widest::default() };
                let layout = Layout::new(card, size, widest);
                let margin = layout.title_top();
                let named = format!("{:?} at {size:?}", card.title);
                assert!(margin > 0.0, "{named}");
                // The title as far from the top edge as the lowest line from
                // the bottom edge, and no closer than its own margin.
                assert!((layout.below(size.1) - margin).abs() < 1e-9, "{named}");
                assert!(margin >= GLYPH * layout.title * TITLE_MARGIN - 1e-9, "{named}");
                let (across, down) = layout.lines.caption();
                for landed in [0.0, 0.5, 1.0] {
                    let (_, top) = layout.caption_at(size.1, landed);
                    let bottom = top + down * GLYPH * layout.caption;
                    assert!(bottom + margin <= size.1 + 1e-9, "{named}: the caption at {bottom}");
                }
                assert!(across > 0.0);
                for words in word_boxes((card, widest), size) {
                    assert!(words.bottom + margin <= size.1 + 1e-9, "{named}: words apart");
                }
            }
        }
        assert_eq!(cards, 8);
    }

    #[test]
    fn the_example_slides_as_the_result_lands_and_nothing_moves_after() {
        let card = Card {
            title: Some(("binary addition".into(), Seconds::ZERO)),
            example: Some(beats()),
            said: vec![
                said("2048", StandsFor::Argument(1)),
                said("+", StandsFor::Function),
                said("2056", StandsFor::Argument(2)),
            ],
            result: Some(Outcome {
                text: "4104".into(),
                colour: Rgb::WHITE,
                turns: Seconds::ZERO,
                unfolds: None,
                lands: Seconds::new(10.0).unwrap(),
            }),
            ..Card::default()
        };
        let size = (1824.0, 474.0);
        let layout = Layout::new(&card, size, Widest::default());
        let tempo = Tempo::DEFAULT;
        let over = PictureBox { left: 600.0, top: 150.0, right: 1200.0, bottom: 300.0 };
        let lines = &layout.lines;
        let (example, result) = (lines.example.width, lines.result.as_ref().unwrap());
        // Where the example starts, the `=` and the result at `local`.
        let placed = |local: f64| {
            let local = Seconds::new(local).unwrap();
            let landed = progress(local, Seconds::new(10.0).unwrap(), tempo.long, tempo.easing);
            let start = layout.in_caption(0.0, 1.0, size.1, landed);
            let equals = layout.in_caption(example + 1.0, 1.0, size.1, landed);
            let (result, scale, _) = layout
                .result_shown(over, size.1, (Seconds::new(10.0).unwrap(), tempo), local)
                .unwrap();
            (start, equals, result, scale)
        };
        // Before it lands, the example alone in the middle; after, the
        // whole caption.
        let unit = GLYPH * layout.caption;
        let (start, ..) = placed(9.0);
        assert!((start.0 - (size.0 - example * unit) / 2.0).abs() < 1e-9);
        let end = 10.0 + tempo.long.get();
        let (start, equals, place, scale) = placed(end);
        let whole = example + 3.0 + result.width;
        assert!((start.0 - (size.0 - whole * unit) / 2.0).abs() < 1e-9);
        assert!((equals.0 - (start.0 + (example + 1.0) * unit)).abs() < 1e-9);
        assert!((place.0 - (start.0 + (example + 3.0) * unit)).abs() < 1e-9);
        assert!((scale - layout.caption).abs() < 1e-9);
        // On the way, each frame a little further, the example by no more
        // than the steepest part of the easing allows; and nothing moves
        // after.
        let frame = 1.0 / 60.0;
        let slide = (size.0 - example * unit) / 2.0 - (size.0 - whole * unit) / 2.0;
        let steepest = 1.875 * slide * frame / tempo.long.get() + 1e-9;
        let mut last = placed(9.5);
        for index in 1..=240 {
            let now = placed(9.5 + f64::from(index) * frame);
            assert!((now.0.0 - last.0.0).abs() <= steepest, "frame {index}");
            assert!((now.1.0 - last.1.0).abs() <= steepest, "frame {index}");
            assert!(now.0.0 <= last.0.0, "frame {index}: the example slides one way");
            last = now;
        }
        let settled = placed(end + 0.1);
        assert_eq!(placed(end + 0.5), settled);
        assert_eq!(placed(end + 3.0), settled);
    }

    #[test]
    fn a_replay_repeats_the_card_s_own_time_and_fades_through_black() {
        let at = |seconds| Seconds::new(seconds).unwrap();
        let mut card = Card { example: Some(beats()), ..Card::default() };
        let tempo = Tempo::DEFAULT;
        // Without a replay, the shot's own time, all of it shown.
        assert_eq!(replayed(&card, at(30.0), tempo), (at(30.0), 1.0));
        card.replay = Some(Replay { at: at(18.7), from: at(0.5), to: at(17.0) });
        let length = 16.5;
        // Before it replays, the card's time as it is, and what it shows
        // fades out just before.
        assert_eq!(replayed(&card, at(10.0), tempo), (at(10.0), 1.0));
        let (time, inside) = replayed(&card, at(18.7 - tempo.short.get() / 2.0), tempo);
        assert!((time.get() - (18.7 - tempo.short.get() / 2.0)).abs() < 1e-12);
        assert!((inside - 0.5).abs() < 1e-6);
        // Then from the example's appearance, faded out, fading in, shown
        // whole, and faded out again at the end of each time.
        assert_eq!(replayed(&card, at(18.7), tempo), (at(0.5), 0.0));
        let (time, inside) = replayed(&card, at(18.7 + 8.0), tempo);
        assert!((time.get() - 8.5).abs() < 1e-9 && inside == 1.0);
        let (time, inside) = replayed(&card, at(18.7 + length - 1e-9), tempo);
        assert!((time.get() - 17.0).abs() < 1e-6 && inside < 1e-6);
        // The same every time round.
        for offset in [0.0, 0.1, 0.37, 4.0, 16.4] {
            let once = replayed(&card, at(18.7 + offset), tempo);
            for times in [1.0, 2.0, 5.0] {
                let again = replayed(&card, at(18.7 + offset + times * length), tempo);
                assert!((again.0.get() - once.0.get()).abs() < 1e-9, "{offset} + {times}");
                assert!((again.1 - once.1).abs() < 1e-6, "{offset} + {times}");
            }
        }
        // Continuous from what it showed through black to each new time.
        let step = 1.0 / 600.0;
        let steepest = (1.875 * step / tempo.short.get()) as f32 + 1e-4;
        let mut last = replayed(&card, at(17.0), tempo).1;
        for index in 1..=(40.0 / step) as u32 {
            let now = replayed(&card, at(17.0 + f64::from(index) * step), tempo).1;
            assert!((now - last).abs() <= steepest, "at {}", 17.0 + f64::from(index) * step);
            last = now;
        }
    }
}
