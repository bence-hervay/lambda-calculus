//! Cards: a component introduced by its title, an example in words whose
//! parts turn into the parts of its term, the reduction, and the result
//! in words, written after the example.
//!
//! Everything on a card moves and fades by the film's [`Tempo`]: its one
//! easing, a short time for every fade and a long one for every move.

use lambda_diagram::Role;

use crate::colour::Rgb;
use crate::motion::{Ink, Mapping, Position, Segment, Shape, Tree, paint};
use crate::picture::PictureBox;
use crate::raster::{Accumulator, Canvas, ScreenRect, TextWriter};
use crate::storyboard::{Card, Said, StandsFor, Tempo};
use crate::time::{Seconds, progress};

/// The pixels of the font a character is across and a line down:
/// unscii-8's eight.
const GLYPH: f64 = 8.0;

/// The words of a card's example written in one line, a space between
/// parts, and where each part starts, in characters.
fn example_line(said: &[Said]) -> (String, Vec<(usize, usize)>) {
    let mut line = String::new();
    let mut spans = Vec::with_capacity(said.len());
    for (index, part) in said.iter().enumerate() {
        if index > 0 {
            line.push(' ');
        }
        let start = line.chars().count();
        line.push_str(&part.text);
        spans.push((start, part.text.chars().count()));
    }
    (line, spans)
}

/// Where a card's texts go in a rectangle of `width` × `height`: the
/// scales of the title, the caption, the example and the result written
/// large, and the bands the title and the caption take.
#[derive(Clone, Copy, Debug)]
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
    /// The characters of the example and of the result.
    lengths: (usize, usize),
}

impl Layout {
    pub(super) fn new(card: &Card, (width, height): (f64, f64)) -> Self {
        let (example, _) = example_line(&card.said);
        let example_length = example.chars().count();
        let result_length = card.result.as_ref().map_or(0, |(text, _, _)| text.chars().count());
        let caption_length = example_length + if result_length > 0 { 3 + result_length } else { 0 };
        let title_length = card.title.as_ref().map_or(0, |(text, _)| text.chars().count());
        let fit = |rows: f64, part: f64, characters: usize| {
            let across = if characters == 0 {
                f64::INFINITY
            } else {
                part * width / (GLYPH * characters as f64)
            };
            (height / (GLYPH * rows)).min(across)
        };
        let title = fit(11.0, 0.9, title_length);
        let caption = fit(15.0, 0.9, caption_length);
        let top = if card.title.is_some() { GLYPH * title * 1.9 } else { 0.0 };
        let bottom = if card.example.is_some() { GLYPH * caption * 2.4 } else { 0.0 };
        Self {
            width,
            title,
            caption,
            example: fit(4.5, 0.8, example_length),
            result: fit(4.5, 0.8, result_length),
            top,
            bottom: bottom.min((height - top).max(0.0)),
            lengths: (example_length, result_length),
        }
    }

    /// Where a line of `characters` written at `scale` starts across, in
    /// the middle.
    fn centred(&self, characters: usize, scale: f64) -> f64 {
        (self.width - GLYPH * scale * characters as f64) / 2.0
    }

    /// The top left of the caption, the whole of it centred: the example,
    /// then ` = ` and the result.
    fn caption_at(&self, height: f64) -> (f64, f64) {
        let (example, result) = self.lengths;
        let characters = example + if result > 0 { 3 + result } else { 0 };
        let top = height - self.bottom + (self.bottom - GLYPH * self.caption) / 2.0;
        (self.centred(characters, self.caption), top)
    }

    /// The middle of the room between the title and the caption, down.
    fn middle(&self, height: f64) -> f64 {
        (self.top + height - self.bottom) / 2.0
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
}

/// Writes the title, the example or the caption, and the result of `card`
/// as they are at `local`, from the start of the shot.
pub(super) fn write_texts(card: &Card, local: Seconds, writing: Writing<'_>) {
    let Writing { canvas, scratch, text, tempo, background, rectangle, opacity } = writing;
    let (width, height) = (rectangle.width, rectangle.height);
    let layout = Layout::new(card, (width, height));
    let at = |(left, top): (f64, f64)| (rectangle.left + left, rectangle.top + top);
    let fade = |from: Seconds| progress(local, from, tempo.short, tempo.easing) as f32;
    if let Some((title, from)) = &card.title {
        let left = layout.centred(title.chars().count(), layout.title);
        let parts = [(title.as_str(), Rgb::WHITE)];
        let place = at((left, GLYPH * layout.title * 0.45));
        text.write_scaled((canvas, scratch), &parts, place, layout.title, fade(*from) * opacity);
    }
    let caption = layout.caption_at(height);
    if let Some((from, turns)) = card.example {
        let (line, _) = example_line(&card.said);
        let length = line.chars().count();
        let large = (layout.centred(length, layout.example), {
            layout.middle(height) - GLYPH * layout.example / 2.0
        });
        let moved = progress(local, turns, tempo.long, tempo.easing);
        let scale = scaled(layout.example, layout.caption, moved);
        let place = (mix(large.0, caption.0, moved), mix(large.1, caption.1, moved));
        let mut parts: Vec<(&str, Rgb)> = Vec::new();
        for (index, said) in card.said.iter().enumerate() {
            if index > 0 {
                parts.push((" ", Rgb::WHITE));
            }
            parts.push((said.text.as_str(), said.colour));
        }
        text.write_scaled((canvas, scratch), &parts, at(place), scale, fade(from) * opacity);
    }
    if let Some((result, colour, from)) = &card.result {
        let length = result.chars().count();
        let large = (
            layout.centred(length, layout.result),
            layout.middle(height) - GLYPH * layout.result / 2.0,
        );
        let (example, _) = layout.lengths;
        let advance = GLYPH * layout.caption;
        let small = (caption.0 + advance * (example + 3) as f64, caption.1);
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
            let right = left + GLYPH * scale * length as f64;
            let bottom = top + GLYPH * scale;
            let corner = |x: f64, y: f64| (x.round() as i64, y.round() as i64);
            canvas.blend_rectangle(
                corner(left - pad, top - pad),
                corner(right + pad, bottom + pad),
                background,
                plate,
            );
        }
        let parts = [(result.as_str(), *colour)];
        text.write_scaled((canvas, scratch), &parts, at(place), scale, fade(*from) * opacity);
        let equals = (caption.0 + advance * (example + 1) as f64, caption.1);
        let parts = [("=", Rgb::WHITE)];
        let shown = fade(leaves) * opacity;
        text.write_scaled((canvas, scratch), &parts, at(equals), layout.caption, shown);
    }
}

/// The boxes of the example's parts written large, in the layer.
fn words_boxes(card: &Card, (width, height): (f64, f64)) -> Vec<PictureBox> {
    let layout = Layout::new(card, (width, height));
    let (line, spans) = example_line(&card.said);
    let left = layout.centred(line.chars().count(), layout.example);
    let top = layout.middle(height) - GLYPH * layout.example / 2.0;
    let advance = GLYPH * layout.example;
    spans
        .iter()
        .map(|&(start, length)| PictureBox {
            left: left + advance * start as f64,
            top,
            right: left + advance * (start + length) as f64,
            bottom: top + advance,
        })
        .collect()
}

/// For each position of `tree`, the term of a component applied to
/// arguments inside `bindings` definitions bound around it, which of
/// `said` it is a part of: the one that stands for its argument, or the
/// one that stands for the rest; none if no words stand for it.
pub(super) fn said_parts(tree: &Tree, bindings: u32, said: &[Said]) -> Vec<Option<usize>> {
    let places = tree.places();
    let rest = said.iter().position(|said| said.stands_for == StandsFor::Rest);
    let mut parts = vec![rest; places.len()];
    let mut at = Position::ROOT;
    // Inside the definitions bound around it.
    for _ in 0..bindings {
        match tree.place(at).shape {
            Shape::App { .. } if tree.place(at.next()).shape == Shape::Abs => {
                at = at.next().next();
            }
            _ => return parts,
        }
    }
    // The component's arguments, the last outermost.
    let mut arguments = Vec::new();
    while let Shape::App { argument } = tree.place(at).shape {
        arguments.push(argument);
        at = at.next();
    }
    arguments.reverse();
    for (index, words) in said.iter().enumerate() {
        if let StandsFor::Argument(number) = words.stands_for
            && let Some(&argument) = arguments.get(number as usize - 1)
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
        let mut part: Vec<Ink> = inks
            .iter()
            .zip(parts)
            .filter(|&(_, part)| *part == Some(index))
            .map(|(ink, _)| {
                let segment = match ink.segment {
                    Segment::Down { column, top, bottom } if bottom > whole.bottom => {
                        Segment::Down { column, top, bottom: reach(bottom) }
                    }
                    segment => segment,
                };
                Ink { segment, opacity: ink.opacity * amount as f32, ..*ink }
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
        for ink in &mut part {
            ink.moving = false;
        }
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
        // A component `λa b. a` bound as a definition, applied to two
        // arguments.
        let term = parse("(λk. k (λx. x) (λy z. z)) (λa b. a)", &mut store).unwrap();
        let mut layouter = Layouter::new(Style::Standard);
        let tree = Tree::new(&mut layouter, &store, term, TreeLimit::DEFAULT).unwrap();
        let said = [
            said("x", StandsFor::Argument(1)),
            said("plus", StandsFor::Rest),
            said("y", StandsFor::Argument(2)),
        ];
        let parts = said_parts(&tree, 1, &said);
        // The binding application, `λk`, the two applications, `k`, the
        // first argument `λx. x`, the second `λy z. z`, and the definition.
        assert_eq!(&parts[..5], [Some(1); 5]);
        assert_eq!(&parts[5..7], [Some(0); 2]);
        assert_eq!(&parts[7..10], [Some(2); 3]);
        assert!(parts[10..].iter().all(|part| *part == Some(1)));
        // With no words for the rest, it has none.
        let parts = said_parts(&tree, 1, &said[..1]);
        assert_eq!(parts.iter().filter(|part| part.is_some()).count(), 2);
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
            let layout = Layout::new(&card, size);
            let (left, top) = layout.caption_at(size.1);
            let caption = "1.5 + 2.25 = 3.75".len() as f64 * GLYPH * layout.caption;
            assert!(left >= 0.0 && left + caption <= size.0);
            assert!(top >= size.1 - layout.bottom && top + GLYPH * layout.caption <= size.1);
            assert!(layout.top + layout.bottom < size.1);
            let boxes = words_boxes(&card, size);
            assert!(boxes.windows(2).all(|pair| pair[0].right < pair[1].left));
            assert!(boxes.iter().all(|part| part.left >= 0.0 && part.right <= size.0));
        }
    }
}
