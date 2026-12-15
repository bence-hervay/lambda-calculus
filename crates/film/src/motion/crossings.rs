//! Where the lines of a picture at rest overlap. A line across never
//! overlaps another line across, nor a line down another line down; but a
//! variable's line crosses the line of every abstraction between it and
//! its binder, and a stem meets the link it hangs on at the link's end. So
//! a pixel of the picture lies under one line or two, and lines added one
//! by one count it twice exactly where a line down and a line across share
//! it.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::ops::Bound;

use super::segments::Segment;
use crate::picture::PictureBox;

/// A column of the picture, ordered as a number.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Column(f64);

impl Eq for Column {}

impl PartialOrd for Column {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Column {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Two lines that share a part of the picture: the one earlier in their
/// order, the later, and what they share.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Crossing {
    /// The earlier line's index.
    pub(super) under: usize,
    /// The later line's index.
    pub(super) over: usize,
    /// The part of the picture both cover.
    pub(super) shared: PictureBox,
}

/// Every place where a line down and a line across of `segments`, each a
/// picture pixel thick, overlap. A sweep down the picture: each line
/// across meets the lines down that reach its row, found by their columns.
pub(super) fn crossings(segments: &[Segment]) -> Vec<Crossing> {
    let mut downs: Vec<(usize, PictureBox)> = Vec::new();
    let mut acrosses: Vec<(usize, PictureBox)> = Vec::new();
    for (index, segment) in segments.iter().enumerate() {
        let rectangle = segment.rectangle();
        if rectangle.right <= rectangle.left || rectangle.bottom <= rectangle.top {
            continue;
        }
        if segment.is_down() {
            downs.push((index, rectangle));
        } else {
            acrosses.push((index, rectangle));
        }
    }
    downs.sort_by(|one, other| one.1.top.total_cmp(&other.1.top));
    acrosses.sort_by(|one, other| one.1.top.total_cmp(&other.1.top));
    // The lines down that have started above the current line across, by
    // the column of their left edge.
    let mut reaching: BTreeMap<Column, Vec<(usize, PictureBox)>> = BTreeMap::new();
    let mut started = 0;
    let mut found = Vec::new();
    for &(across, line) in &acrosses {
        while let Some(&(down, rectangle)) = downs.get(started)
            && rectangle.top < line.bottom
        {
            reaching.entry(Column(rectangle.left)).or_default().push((down, rectangle));
            started += 1;
        }
        // A line down a pixel wide meets the line across if its left edge
        // is less than a pixel left of the line's.
        let columns =
            (Bound::Excluded(Column(line.left - 1.0)), Bound::Excluded(Column(line.right)));
        for (_, lines) in reaching.range_mut(columns) {
            // The lines across come in order down the picture: a line down
            // that ends above this one ends above every one after it.
            lines.retain(|(_, rectangle)| rectangle.bottom > line.top);
            for &(down, rectangle) in lines.iter() {
                let shared = PictureBox {
                    left: rectangle.left.max(line.left),
                    top: rectangle.top.max(line.top),
                    right: rectangle.right.min(line.right),
                    bottom: rectangle.bottom.min(line.bottom),
                };
                if shared.left < shared.right && shared.top < shared.bottom {
                    found.push(Crossing {
                        under: down.min(across),
                        over: down.max(across),
                        shared,
                    });
                }
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use lambda_diagram::{Layouter, Style};
    use lambda_syntax::named::parse;
    use lambda_term::TermStore;

    use super::*;
    use crate::colour::Rgb;
    use crate::motion::{Ink, Mapping, Tree, TreeLimit, node_segments, paint};
    use crate::raster::Accumulator;

    #[test]
    fn a_picture_drawn_smaller_counts_each_of_its_pixels_once() {
        // A variable crossing the lines of three abstractions besides its
        // binder's; a stem meeting the link it hangs on; and both, many
        // times.
        for (text, least) in [
            ("λx. λa. λb. λc. x", 3),
            ("(λx. x) (λy. y)", 1),
            ("λf x. f (f x)", 2),
            ("λx a b c. x (λy. a y) (c b)", 4),
        ] {
            let mut store = TermStore::new();
            let term = parse(text, &mut store).unwrap();
            let mut layouter = Layouter::new(Style::Standard);
            let tree = Tree::new(&mut layouter, &store, term, TreeLimit::DEFAULT).unwrap();
            let segments = node_segments(&tree);
            // The picture's pixels, each once; the lines cover as many and
            // as many again as they share.
            let mut lit = HashSet::new();
            let mut covered = 0.0;
            for segment in &segments {
                let rectangle = segment.rectangle();
                covered += (rectangle.right - rectangle.left) * (rectangle.bottom - rectangle.top);
                for column in rectangle.left as i64..rectangle.right as i64 {
                    for row in rectangle.top as i64..rectangle.bottom as i64 {
                        lit.insert((column, row));
                    }
                }
            }
            let found = crossings(&segments);
            assert!(found.len() >= least, "{text}: {} crossings", found.len());
            let shared: f64 = found
                .iter()
                .map(|crossing| {
                    let PictureBox { left, top, right, bottom } = crossing.shared;
                    assert!(crossing.under < crossing.over, "{text}");
                    (right - left) * (bottom - top)
                })
                .sum();
            assert_eq!(covered - shared, lit.len() as f64, "{text}");
            let inks: Vec<Ink> = segments
                .iter()
                .map(|&segment| Ink::resting(segment, Rgb::WHITE, 1.0, false))
                .collect();
            let whole = tree.whole();
            for divisor in [1u32, 2, 3, 7] {
                let scale = 1.0 / f64::from(divisor);
                let size = |length: f64| (length * scale).ceil() as u32 + 1;
                let mut accumulator = Accumulator::new(size(whole.right), size(whole.bottom));
                let mapping = Mapping { left: 0.0, top: 0.0, across: scale, down: scale };
                paint(&inks, mapping, &mut accumulator);
                let mut counted = 0.0;
                for row in 0..accumulator.height() {
                    for column in 0..accumulator.width() {
                        let (light, cover) = accumulator.pixel(column, row);
                        assert!(cover <= 1.0 + 1e-5, "{text} at 1/{divisor}: {cover}");
                        assert!((light[0] - cover).abs() < 1e-5, "{text}: white");
                        counted += f64::from(cover);
                    }
                }
                let counted = counted / (scale * scale);
                assert!(
                    (counted - lit.len() as f64).abs() < 1e-3,
                    "{text} at 1/{divisor}: {counted} pixels, the picture has {}",
                    lit.len()
                );
            }
        }
    }
}
