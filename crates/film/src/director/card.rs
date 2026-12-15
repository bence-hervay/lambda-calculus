//! Cards: a component introduced by its title, an example in words whose
//! parts turn into the parts of its term, the reduction, and the result
//! in words, written after the example.
//!
//! Everything on a card moves and fades by the film's [`Tempo`]: its one
//! easing, a short time for every fade and a long one for every move.

use lambda_diagram::Role;

use super::notation::{Laid, Mark, lay, line};
use crate::colour::Rgb;
use crate::motion::{Ink, Mapping, Position, Segment, Shape, Tree, paint};
use crate::picture::PictureBox;
use crate::raster::{Accumulator, Canvas, ScreenRect, TextWriter};
use crate::storyboard::{Card, Said, StandsFor, Tempo};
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
}

impl Lines {
    fn new(card: &Card, total: Option<u64>) -> Self {
        let parts: Vec<Laid> = card.said.iter().map(|said| lay(&said.text)).collect();
        let (example, starts) = line(&parts);
        Self {
            parts,
            example,
            starts,
            result: card.result.as_ref().map(|(text, _, _)| lay(text)),
            count: total.map(|total| lay(&counted(total))),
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

/// Where a card's texts go in a rectangle of `width` × `height`: the
/// scales of the title, the caption, the example and the result written
/// large, and the bands the title and the caption take.
#[derive(Clone, Debug)]
pub(super) struct Layout {
    width: f64,
    title: f64,
    caption: f64,
    example: f64,
    result: f64,
    /// The band at the top the title takes.
    pub(super) top: f64,
    /// The band at the bottom the caption takes.
    pub(super) bottom: f64,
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
        let top = if card.title.is_some() { GLYPH * title * 1.9 } else { 0.0 };
        let bottom =
            if card.example.is_some() { GLYPH * caption_scale * (caption.1 + 1.4) } else { 0.0 };
        let result = lines
            .result
            .as_ref()
            .map_or(1.0, |result| fit(4.5, 0.8, (result.width, result.height)));
        Self {
            width,
            title,
            caption: caption_scale,
            example: fit(4.5, 0.8, (lines.example.width, lines.example.height)),
            result,
            top,
            bottom: bottom.min((height - top).max(0.0)),
            lines,
        }
    }

    /// Where a line `across` characters wide written at `scale` starts
    /// across, in the middle.
    fn centred(&self, across: f64, scale: f64) -> f64 {
        (self.width - GLYPH * scale * across) / 2.0
    }

    /// The top left of the caption, the whole of it centred.
    fn caption_at(&self, height: f64) -> (f64, f64) {
        let (across, down) = self.lines.caption();
        let top = height - self.bottom + (self.bottom - GLYPH * self.caption * down) / 2.0;
        (self.centred(across, self.caption), top)
    }

    /// The middle of the room between the title and the caption, down.
    fn middle(&self, height: f64) -> f64 {
        (self.top + height - self.bottom) / 2.0
    }

    /// The top left of `laid` written large at `scale` in the middle.
    fn large(&self, laid: &Laid, scale: f64, height: f64) -> (f64, f64) {
        (self.centred(laid.width, scale), self.middle(height) - GLYPH * scale * laid.height / 2.0)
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
    /// The colour behind everything.
    pub(super) background: Rgb,
    /// The layer's rectangle on the frame.
    pub(super) rectangle: ScreenRect,
    /// How much of the layer shows.
    pub(super) opacity: f32,
    /// The steps the card's reduction has taken, and all it takes, if it
    /// counts them.
    pub(super) steps: Option<(u64, u64)>,
    /// The colour every text turns to, and how far, from 0 to 1.
    pub(super) tint: (Rgb, f32),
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

/// Writes the title, the example or the caption, the result and the count
/// of steps of `card` as they are at `local`, from the start of the shot.
pub(super) fn write_texts(card: &Card, local: Seconds, writing: Writing<'_>) {
    let Writing { canvas, scratch, text, tempo, background, rectangle, opacity, steps, tint } =
        writing;
    let tinted = |colour: Rgb| colour.blended(tint.0, tint.1);
    let (width, height) = (rectangle.width, rectangle.height);
    let layout = Layout::new(card, (width, height), steps.map(|(_, total)| total));
    let lines = &layout.lines;
    let at = |(left, top): (f64, f64)| (rectangle.left + left, rectangle.top + top);
    let fade = |from: Seconds| progress(local, from, tempo.short, tempo.easing) as f32;
    if let Some((title, from)) = &card.title {
        let left = layout.centred(title.chars().count() as f64, layout.title);
        let parts = [(title.as_str(), tinted(Rgb::WHITE))];
        let place = at((left, GLYPH * layout.title * 0.45));
        text.write_scaled((canvas, scratch), &parts, place, layout.title, fade(*from) * opacity);
    }
    let caption = layout.caption_at(height);
    let (_, caption_height) = lines.caption();
    let unit = GLYPH * layout.caption;
    // The top of a piece `down` lines high in the caption.
    let in_caption = |left: f64, down: f64| {
        (caption.0 + left * unit, caption.1 + (caption_height - down) / 2.0 * unit)
    };
    if let Some((from, turns)) = card.example {
        let large = layout.large(&lines.example, layout.example, height);
        let small = in_caption(0.0, lines.example.height);
        let moved = progress(local, turns, tempo.long, tempo.easing);
        let scale = scaled(layout.example, layout.caption, moved);
        let place = (mix(large.0, small.0, moved), mix(large.1, small.1, moved));
        let shown = fade(from) * opacity;
        let unit = GLYPH * scale;
        for ((said, part), start) in card.said.iter().zip(&lines.parts).zip(&lines.starts) {
            let down = (lines.example.height - part.height) / 2.0;
            let corner = at((place.0 + start * unit, place.1 + down * unit));
            write_laid((canvas, scratch, text), part, corner, scale, (tinted(said.colour), shown));
        }
        if let (Some((now, _)), Some(count)) = (steps, &lines.count) {
            // The count follows the caption from the start, a character
            // after where the result goes.
            let across = lines.example.width
                + lines.result.as_ref().map_or(0.0, |result| 3.0 + result.width);
            let corner = at(in_caption(across + 1.0, count.height));
            let words = lay(&counted(now));
            let shown = fade(turns.plus(tempo.long)) * opacity;
            write_laid(
                (canvas, scratch, text),
                &words,
                corner,
                layout.caption,
                (tinted(Rgb::grey(0.75)), shown),
            );
        }
    }
    if let (Some((_, colour, from)), Some(result)) = (&card.result, &lines.result) {
        let large = layout.large(result, layout.result, height);
        let small = in_caption(lines.example.width + 3.0, result.height);
        // It appears, is held as long as a move takes, and then moves.
        let leaves = from.plus(tempo.long);
        let moved = progress(local, leaves, tempo.long, tempo.easing);
        let scale = scaled(layout.result, layout.caption, moved);
        let place = (mix(large.0, small.0, moved), mix(large.1, small.1, moved));
        // Written large over the term, on a plate of the background.
        let plate = fade(*from) * opacity * (1.0 - moved as f32) * 0.85;
        if plate > 0.0 {
            let pad = GLYPH * scale * 0.4;
            let (left, top) = at(place);
            let right = left + GLYPH * scale * result.width;
            let bottom = top + GLYPH * scale * result.height;
            let corner = |x: f64, y: f64| (x.round() as i64, y.round() as i64);
            canvas.blend_rectangle(
                corner(left - pad, top - pad),
                corner(right + pad, bottom + pad),
                background,
                plate,
            );
        }
        let shown = fade(*from) * opacity;
        write_laid((canvas, scratch, text), result, at(place), scale, (tinted(*colour), shown));
        let equals = at(in_caption(lines.example.width + 1.0, 1.0));
        let parts = [("=", tinted(Rgb::WHITE))];
        let shown = fade(leaves) * opacity;
        text.write_scaled((canvas, scratch), &parts, equals, layout.caption, shown);
    }
}

/// The boxes of the example's parts written large, in the layer.
fn words_boxes(card: &Card, (width, height): (f64, f64)) -> Vec<PictureBox> {
    let layout = Layout::new(card, (width, height), None);
    let lines = &layout.lines;
    let (left, top) = layout.large(&lines.example, layout.example, height);
    let unit = GLYPH * layout.example;
    lines
        .parts
        .iter()
        .zip(&lines.starts)
        .map(|(part, start)| {
            let down = top + (lines.example.height - part.height) / 2.0 * unit;
            PictureBox {
                left: left + start * unit,
                top: down,
                right: left + (start + part.width) * unit,
                bottom: down + part.height * unit,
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

/// The colours of the positions of the first state: each in the colour of
/// the words it is a part of, or `plain`.
pub(super) fn said_colours(parts: &[Option<usize>], said: &[Said], plain: Rgb) -> Vec<Rgb> {
    parts.iter().map(|part| part.map_or(plain, |index| said[index].colour)).collect()
}

/// Draws the first state's lines, `inks`, position by position, as they
/// come out of the words of the example: each part of the term `amount`
/// of the way, from 0 to 1, from the box of its words written large to
/// where `mapping` draws it, growing from their size to its own, and
/// fading in.
pub(super) fn draw_said(
    card: &Card,
    (inks, parts, own): (&[Ink], &[Option<usize>], &[Option<PictureBox>]),
    (mapping, size): (Mapping, (f64, f64)),
    amount: f64,
    accumulator: &mut Accumulator,
) {
    let boxes = words_boxes(card, size);
    for (index, from) in boxes.iter().enumerate() {
        let Some(Some(whole)) = own.get(index).copied() else {
            continue;
        };
        // The lines the applications around the part lengthen grow down
        // as it lands.
        let reach = |end: f64| whole.bottom + (end - whole.bottom).max(0.0) * amount;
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
                Ink::resting(segment, ink.colour, ink.opacity * amount as f32, ink.emphasised)
            })
            .collect();
        let (picture_width, picture_height) =
            ((whole.right - whole.left).max(1.0), (whole.bottom - whole.top).max(1.0));
        let start = ((from.right - from.left) / picture_width)
            .min((from.bottom - from.top) / picture_height)
            .max(1e-6);
        let (across, down) =
            (scaled(start, mapping.across, amount), scaled(start, mapping.down, amount));
        let centre = ((whole.left + whole.right) / 2.0, (whole.top + whole.bottom) / 2.0);
        let landed =
            ((centre.0 - mapping.left) * mapping.across, (centre.1 - mapping.top) * mapping.down);
        let at = (
            mix((from.left + from.right) / 2.0, landed.0, amount),
            mix((from.top + from.bottom) / 2.0, landed.1, amount),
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

    #[test]
    fn a_card_keeps_its_caption_and_title_inside_it() {
        let card = Card {
            title: Some(("floating-point addition".into(), Seconds::ZERO)),
            example: Some((Seconds::ZERO, Seconds::ZERO)),
            said: vec![
                said("1.5", StandsFor::Argument(2)),
                said("+", StandsFor::Rest),
                said("2.25", StandsFor::Argument(3)),
            ],
            result: Some(("3.75".into(), Rgb::WHITE, Seconds::ZERO)),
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
            let boxes = words_boxes(&card, size);
            assert!(boxes.windows(2).all(|pair| pair[0].right < pair[1].left));
            assert!(boxes.iter().all(|part| part.left >= 0.0 && part.right <= size.0));
        }
    }
}
