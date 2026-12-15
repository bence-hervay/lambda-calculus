//! A display's diagram unfolded into its screen, line by line.
//!
//! A display's diagram lays its rows of pixels out one after another, a
//! ribbon; each pixel's cell is a square of it ([`Ribbon`]). Unfolding
//! moves the lines in each row's cells to that row's place on the screen,
//! so that the rows come to lie one under another, and fades the lines
//! outside every cell, the tries that hold the pixels, as they go, and
//! those in the cells of unlit pixels, as a page's screen leaves them out,
//! so that what is lit stands on black.

use crate::motion::{Ink, Segment};
use crate::picture::PictureBox;
use crate::source::Ribbon;

/// The part of the line of `segment` from `from` to `to` along it.
fn piece(segment: Segment, (from, to): (f64, f64)) -> Segment {
    match segment {
        Segment::Down { column, .. } => Segment::Down { column, top: from, bottom: to },
        Segment::Across { row, .. } => Segment::Across { row, left: from, right: to },
    }
}

/// `segment` moved `across` and `down`.
fn moved(segment: Segment, (across, down): (f64, f64)) -> Segment {
    match segment {
        Segment::Down { column, top, bottom } => {
            Segment::Down { column: column + across, top: top + down, bottom: bottom + down }
        }
        Segment::Across { row, left, right } => {
            Segment::Across { row: row + down, left: left + across, right: right + across }
        }
    }
}

/// A pixel's cell in a display's diagram and how far it has moved.
struct Cell {
    /// Its square of the diagram.
    square: PictureBox,
    /// How far it has moved, across and down.
    away: (f64, f64),
    /// Whether its pixel is lit.
    lit: bool,
}

/// Appends to `out` the lines `inks` of a display's diagram, laid out as
/// `ribbon` says, `amount` of the way, from 0 to 1, unfolded into its
/// screen, `lit` saying which of its pixels are lit, row after row: the
/// piece of each line in the cells of a row moved towards that row's
/// place, the first row staying where it is, those in an unlit pixel's
/// cell fading as they go, and every other piece fading where it is.
/// Returns the box the cells are in, so moved.
///
/// # Panics
///
/// Panics if `lit` does not say of every pixel of the display whether it
/// is lit.
pub(super) fn unfold(
    inks: &[Ink],
    (ribbon, lit): (Ribbon, &[bool]),
    amount: f64,
    out: &mut Vec<Ink>,
) -> PictureBox {
    let (columns, rows) = (ribbon.shape.columns, ribbon.shape.rows);
    assert_eq!(lit.len() as u64, ribbon.shape.pixels(), "a pixel lit or not for every cell");
    let side = f64::from(ribbon.side());
    let first = ribbon.row_offset(0);
    let mut cells: Vec<Cell> = Vec::with_capacity(lit.len());
    for row in 0..rows {
        let (along, up) = ribbon.row_offset(row);
        let away = ((first.0 - along) * amount, (first.1 - up) * amount);
        let top = f64::from(row) * side + up;
        for column in 0..columns {
            let left = along + f64::from(column) * side;
            let square = PictureBox { left, top, right: left + side, bottom: top + side };
            cells.push(Cell { square, away, lit: lit[(row * columns + column) as usize] });
        }
    }
    let fading = (1.0 - amount) as f32;
    let mut pieces: Vec<(f64, f64)> = Vec::new();
    for ink in inks {
        let segment = ink.segment();
        // The line's middle, across it, and its extent along it.
        let (middle, span) = match segment {
            Segment::Down { column, top, bottom } => (column, (top, bottom)),
            Segment::Across { row, left, right } => (row, (left, right)),
        };
        pieces.clear();
        for cell in &cells {
            let PictureBox { left, top, right, bottom } = cell.square;
            // Where the line runs through the cell, along it.
            let (low, high, inside) = match segment {
                Segment::Down { .. } => (top, bottom, (left..right).contains(&middle)),
                Segment::Across { .. } => (left, right, (top..bottom).contains(&middle)),
            };
            let (from, to) = (span.0.max(low), span.1.min(high));
            if inside && from < to {
                pieces.push((from, to));
                let opacity = if cell.lit { ink.opacity } else { ink.opacity * fading };
                if opacity > 0.0 {
                    let line = moved(piece(segment, (from, to)), cell.away);
                    out.push(Ink::resting(line, ink.colour, opacity, ink.emphasised));
                }
            }
        }
        // What lies outside every cell fades where it is.
        pieces.sort_by(|one, other| one.0.total_cmp(&other.0));
        let opacity = ink.opacity * fading;
        let mut at = span.0;
        for &(from, to) in pieces.iter().chain([&(span.1, span.1)]) {
            if from > at && opacity > 0.0 {
                let line = piece(segment, (at, from));
                out.push(Ink::resting(line, ink.colour, opacity, ink.emphasised));
            }
            at = at.max(to);
        }
    }
    cells
        .iter()
        .map(|cell| {
            let (across, down) = cell.away;
            let PictureBox { left, top, right, bottom } = cell.square;
            PictureBox {
                left: left + across,
                top: top + down,
                right: right + across,
                bottom: bottom + down,
            }
        })
        .reduce(PictureBox::union)
        .expect("a display has pixels")
}

#[cfg(test)]
mod tests {
    use lambda_library::components::display::grid::{Position, Shape, cell_origin};
    use lambda_library::components::display::pixel::PixelSize;

    use super::*;
    use crate::colour::Rgb;

    fn ink(segment: Segment) -> Ink {
        Ink::resting(segment, Rgb::WHITE, 1.0, false)
    }

    /// How long the lines of `inks` are, all together.
    fn length(inks: &[Ink]) -> f64 {
        inks.iter()
            .map(|ink| match ink.segment() {
                Segment::Down { top, bottom, .. } => bottom - top,
                Segment::Across { left, right, .. } => right - left,
            })
            .sum()
    }

    #[test]
    fn the_lines_in_a_row_s_lit_cells_move_to_the_row_s_place_and_the_rest_fades() {
        let size = PixelSize::new(4).unwrap();
        let shape = Shape { columns: 2, rows: 3 };
        let ribbon = Ribbon { size, shape };
        let side = f64::from(ribbon.side());
        let origin = |column, row| {
            let origin = cell_origin(size, shape, Position { column, row }).unwrap();
            (f64::from(origin.column.get()), f64::from(origin.row.get()))
        };
        // A line down the middle of the second cell of the last row, and a
        // line across from the first row's first cell to past the last
        // row's cells.
        let (left, top) = origin(1, 2);
        let down = Segment::Down { column: left + 1.5, top: top + 1.0, bottom: top + 3.0 };
        let first = origin(0, 0);
        let end = origin(1, 2).0 + side + 7.0;
        let across = Segment::Across { row: first.1 + 0.5, left: first.0, right: end };
        let inks = [ink(down), ink(across)];
        // Every pixel lit but the first of the second row.
        let lit = [true, true, false, true, true, true];
        // Folded, nothing moves and nothing fades.
        let mut out = Vec::new();
        unfold(&inks, (ribbon, &lit), 0.0, &mut out);
        assert!((length(&out) - (2.0 + (end - first.0))).abs() < 1e-9);
        assert!(out.iter().all(|ink| ink.opacity == 1.0));
        // Unfolded, the line in the last row's cell lies where that cell is
        // on the screen, the first row's cells where they were.
        out.clear();
        let cells = unfold(&inks, (ribbon, &lit), 1.0, &mut out);
        let screen = PictureBox {
            left: first.0,
            top: first.1,
            right: first.0 + 2.0 * side,
            bottom: first.1 + 3.0 * side,
        };
        assert_eq!(cells, screen);
        let (column, top) = (first.0 + side + 1.5, first.1 + 2.0 * side + 1.0);
        let moved = Segment::Down { column, top, bottom: top + 2.0 };
        assert!(out.iter().any(|ink| ink.segment() == moved));
        let kept = Segment::Across { row: first.1 + 0.5, left: first.0, right: first.0 + side };
        assert!(out.iter().any(|ink| ink.segment() == kept && ink.opacity == 1.0));
        // Whatever is outside the cells, or in the unlit pixel's, is gone:
        // what is left is the line down and the line across the cells of
        // each row, every row's cells on the same rows of the picture, but
        // the unlit one.
        assert!((length(&out) - (2.0 + 3.0 * 2.0 * side - side)).abs() < 1e-9);
        out.clear();
        unfold(&inks, (ribbon, &lit), 0.25, &mut out);
        let faded = |ink: &&Ink| (ink.opacity - 0.75).abs() < 1e-6;
        // The pieces between one row's cells and the next's, the unlit
        // cell's, and the end past the last cell.
        let fading: Vec<Segment> = out.iter().filter(faded).map(Ink::segment).collect();
        assert_eq!(fading.len(), 4, "{fading:?}");
    }
}
