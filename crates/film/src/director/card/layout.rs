//! Where a card writes its title, its counts, its example, its caption
//! and its result, and how large, from its words alone.

use crate::director::Count;
use crate::director::counter::Columns;
use crate::director::notation::{Laid, lay, line};
use crate::picture::PictureBox;
use crate::storyboard::{Card, Tempo};
use crate::time::{Seconds, progress};

/// The pixels of the font a character is across and a line down:
/// unscii-8's eight.
pub(super) const GLYPH: f64 = 8.0;

/// The counts a card writes in its corner: the beta-steps its reduction
/// has taken, and the bits of binary lambda calculus of the term they
/// have reached.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::director) struct Counts {
    pub(in crate::director) steps: u64,
    pub(in crate::director) bits: u64,
}

impl Counts {
    /// The counts as written, from the top: the steps, and the bits.
    pub(super) fn written(self) -> [Count; 2] {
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
pub(in crate::director) struct Widest {
    pub(in crate::director) title: usize,
    pub(in crate::director) counts: Option<usize>,
    /// How much of its counts a card writes now, from 1, all of them, to
    /// 0, none, when its title has the room they leave.
    pub(in crate::director) counting: f64,
}

impl Default for Widest {
    fn default() -> Self {
        Self { title: 0, counts: None, counting: 1.0 }
    }
}

impl Widest {
    /// The same writing, of which a card writes `share` of the counts.
    pub(in crate::director) const fn counting(self, share: f64) -> Self {
        Self { counting: share, ..self }
    }

    /// The widest writing of `cards`, each with its counts at their most
    /// if it counts.
    pub(in crate::director) fn of<'a>(
        cards: impl IntoIterator<Item = (&'a Card, Option<Counts>)>,
    ) -> Self {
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
pub(super) struct Lines {
    /// Each part of the example.
    pub(super) parts: Vec<Laid>,
    /// The example in one line.
    pub(super) example: Laid,
    /// Where each part starts across in it.
    pub(super) starts: Vec<f64>,
    /// The result.
    pub(super) result: Option<Laid>,
    /// How many characters the widest counts of any card of the film are
    /// at their most, written in the card's corner, if the card writes
    /// them at all.
    pub(super) counts: Option<f64>,
    /// How much of them it writes.
    pub(super) counting: f64,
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
pub(super) const RISEN: (f64, f64) = (0.85, 0.7);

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
pub(in crate::director) struct Layout {
    width: f64,
    pub(super) title: f64,
    pub(super) caption: f64,
    pub(super) example: f64,
    pub(super) spread: f64,
    result: f64,
    pub(super) count: f64,
    /// The band at the top the title and the counts take.
    pub(in crate::director) top: f64,
    /// The band at the bottom the caption takes, and the edge under it.
    pub(in crate::director) bottom: f64,
    /// The clear edge under the caption.
    edge: f64,
    /// How far the title stands from the top edge: as far as the lowest
    /// line of the writing from the bottom edge.
    title_top: f64,
    pub(super) lines: Lines,
}

impl Layout {
    /// The layout of `card` in a rectangle of `width` × `height`, among
    /// cards whose writing is at most `widest`.
    pub(in crate::director) fn new(
        card: &Card,
        (width, height): (f64, f64),
        widest: Widest,
    ) -> Self {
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
    pub(super) const fn title_at(&self) -> (f64, f64) {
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
    pub(super) fn count_at(&self, columns: Columns, count: &Count, line: usize) -> (f64, f64) {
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
    pub(super) fn result_shown(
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
    pub(super) fn in_caption(&self, left: f64, down: f64, height: f64, landed: f64) -> (f64, f64) {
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
    pub(super) fn middle(&self, height: f64) -> f64 {
        (self.top + height - self.bottom) / 2.0
    }

    /// The top left of `laid` written large at `scale` in the middle.
    pub(super) fn large(&self, laid: &Laid, scale: f64, height: f64) -> (f64, f64) {
        (self.centred(laid.width, scale), self.middle(height) - GLYPH * scale * laid.height / 2.0)
    }

    /// The middle across of the share of the width the part `index` of
    /// the example has.
    pub(super) fn share(&self, index: usize) -> f64 {
        let count = self.lines.parts.len().max(1) as f64;
        self.width * (2.0 * index as f64 + 1.0) / (2.0 * count)
    }

    /// The top left of the part `index` of the example written apart
    /// along the bottom, in the middle of its share of the width: on the
    /// middle of the caption's line, but no lower than the caption's foot,
    /// so that it keeps the caption's margin from the bottom edge, nor
    /// higher than the caption's band.
    pub(super) fn apart(&self, index: usize, height: f64) -> (f64, f64) {
        let part = &self.lines.parts[index];
        let high = GLYPH * self.spread * part.height;
        let foot = self.caption_at(height, 0.0).1 + GLYPH * self.caption * self.lines.caption().1;
        let top =
            (self.caption_middle(height) - high / 2.0).min(foot - high).max(height - self.bottom);
        (self.share(index) - GLYPH * self.spread * part.width / 2.0, top)
    }
}

/// The top left, of a box `size` wide and high, that puts its middle on
/// the middle of `to`.
fn centred_on(to: PictureBox, size: (f64, f64)) -> (f64, f64) {
    ((to.left + to.right - size.0) / 2.0, (to.top + to.bottom - size.1) / 2.0)
}

/// A value `amount` of the way from `from` to `to`, on a straight line.
pub(super) fn mix(from: f64, to: f64, amount: f64) -> f64 {
    from + (to - from) * amount
}

/// A scale `amount` of the way from `from` to `to` by a constant ratio.
pub(super) fn scaled(from: f64, to: f64, amount: f64) -> f64 {
    from * (to / from).powf(amount)
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::colour::Rgb;
    use crate::director::card::examples::{beats, said};
    use crate::director::card::words::word_boxes;
    use crate::motion::TreeLimit;
    use crate::storyboard::{Outcome, StandsFor, stories};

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

        use crate::director::layer::Slot;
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
            let reduced =
                crate::director::cast::reduction(library.store().clone(), applied.term, *engine);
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
}
