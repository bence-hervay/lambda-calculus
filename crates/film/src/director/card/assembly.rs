//! The parts of a card's term drawn as on their own and joined on the
//! white base of the term they make.

use super::layout::{mix, scaled};
use super::words::rising_box;
use crate::colour::Rgb;
use crate::motion::{Ink, Mapping, Segment, paint};
use crate::picture::PictureBox;
use crate::raster::Accumulator;
use crate::storyboard::{Beats, Tempo};
use crate::time::{Seconds, progress};

/// The first state's lines, `inks`, one for each position, `parts` saying
/// which position is in which part, cut into the pieces the parts are drawn
/// with, the roots they are lengthened or shortened by, and the base that
/// joins them.
#[derive(Clone, Debug, Default)]
pub(in crate::director) struct Assembly {
    /// The lines of each part as it is drawn on its own, but for its root:
    /// its positions' lines, the line down of its root cut at the foot of
    /// its own lines, `own`, or at the link it meets if that is higher.
    pub(in crate::director) pieces: Vec<Vec<Ink>>,
    /// The root of each part whose line the term lengthens or shortens.
    pub(in crate::director) roots: Vec<Option<Root>>,
    /// The rest, in white: the links of the applications that join the
    /// parts, each whole, with the line down from its left end to the next
    /// link or to the root of the term, and the lines of every position in
    /// no part.
    pub(in crate::director) base: Vec<Ink>,
}

/// The root of a part, in its colour: its line down from the foot of its
/// own lines, `from`, to the top edge of the line of the base across that
/// it meets, `to`, the link of the application it is the function or the
/// argument of. Below the foot if the term lengthens the line, the root
/// stretching down to the link as the parts gather; above it if the part
/// reaches as deep as the link, its last unit going as the part rises, so
/// that no line of a part covers a link.
#[derive(Clone, Copy, Debug)]
pub(in crate::director) struct Root {
    /// The middle of its column.
    pub(in crate::director) column: f64,
    /// Where it starts: the foot of the part's own lines.
    pub(in crate::director) from: f64,
    /// Where it ends: the top edge of the link.
    pub(in crate::director) to: f64,
    /// Its colour, opacity and emphasis.
    pub(in crate::director) ink: Ink,
}

impl Root {
    /// Whether it stretches down, rather than going.
    pub(in crate::director) fn stretches(&self) -> bool {
        self.to > self.from
    }

    /// The line `amount` of the way, from 0 to 1: from nothing at the foot
    /// to the link if it stretches; from the link to the foot, shrinking
    /// to nothing at the link, if it goes.
    pub(in crate::director) fn at(&self, amount: f64) -> Ink {
        let reached = mix(self.from, self.to, amount);
        let (top, bottom) =
            if self.stretches() { (self.from, reached) } else { (self.to, reached) };
        let segment = Segment::Down { column: self.column, top, bottom };
        Ink::resting(segment, self.ink.colour, self.ink.opacity, self.ink.emphasised)
    }
}

/// Cuts `inks` into the pieces, their roots and the base, as [`Assembly`]
/// says.
pub(in crate::director) fn assembled(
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
pub(in crate::director) fn draw_parts(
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

    use super::*;

    use crate::director::card::words::{said_boxes, said_parts};
    use crate::motion::{Tree, TreeLimit};
    use crate::storyboard::{StandsFor, stories};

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
}
