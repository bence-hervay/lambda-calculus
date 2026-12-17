//! An example's words, the parts of the term each stands for, and the
//! terms rising from their words to their places.

use super::layout::{GLYPH, Layout, RISEN, Widest, mix, scaled};
use crate::camera::LARGEST_PIXEL;
use crate::colour::Rgb;
use crate::motion::{Mapping, Position, Shape, Tree};
use crate::picture::PictureBox;
use crate::storyboard::{Card, Said, StandsFor, Tempo};
use crate::time::{Seconds, progress};

/// The box on the layer of the term of each part of `card`'s example once
/// it has risen, over its words in the middle of the room, among cards
/// whose writing is at most `widest`: its own lines, `own`, drawn at the
/// scales `mapping` draws the whole term at, grown or shrunk alike to take
/// as much of the room as it may, but no pixel of the picture larger than
/// the largest a camera draws.
pub(in crate::director) fn risen_boxes(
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
pub(in crate::director) fn word_boxes(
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
pub(in crate::director) fn said_parts(
    tree: &Tree,
    arguments: Option<u32>,
    said: &[Said],
) -> Vec<Option<usize>> {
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
pub(in crate::director) fn said_boxes(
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
pub(in crate::director) fn part_colour(
    card: &Card,
    part: Option<usize>,
    local: Seconds,
    tempo: Tempo,
) -> Rgb {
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
pub(super) fn rising_box(words: PictureBox, risen: PictureBox, amount: f64) -> PictureBox {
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

#[cfg(test)]
mod tests {
    use lambda_diagram::{Layouter, Style};
    use lambda_syntax::named::parse;
    use lambda_term::TermStore;

    use super::*;
    use crate::director::card::examples::{beats, said};
    use crate::motion::TreeLimit;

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
}
