//! Where a display's screen lies in its picture.
//!
//! A display's diagram lays its rows of pixels out one after another, a
//! ribbon far wider than high, and every pixel's cell is a square of that
//! ribbon; its screen is those squares cut out and put in the display's
//! columns and rows ([`screen`](lambda_library::components::display::grid::screen)).
//! A [`Ribbon`] says where each row of the screen is in the ribbon, so
//! that a film can show the one turning into the other.
//!
//! The geometry is the library's: it is not exposed there, so it is
//! written again here and checked against the library's screen.

use lambda_library::components::display::grid::{Shape, cell_side};
use lambda_library::components::display::pixel::PixelSize;

/// Where the cells of a display's screen lie in its picture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Ribbon {
    /// The side of a pixel's cell, in pixels of the picture.
    pub side: u32,
    /// The row of the picture at which every cell begins.
    pub top: u32,
    /// The columns of the picture from a row of cells to the next.
    pub row_width: u64,
    /// The display's columns and rows of pixels.
    pub shape: Shape,
}

impl Ribbon {
    /// The ribbon of a display of pixels of `size` and `shape`.
    #[must_use]
    pub fn new(size: PixelSize, shape: Shape) -> Self {
        let pitch = u64::from(size.pitch().0);
        // Every row of pixels has a slot of its own and one a pixel's
        // pitch for each column, four columns of the picture a slot.
        let slots = 1 + u64::from(shape.columns) * pitch;
        // The cells begin four rows above the line of a pixel's binder,
        // whose band is the one below the binders of both tries and the
        // pixel's own, the line of band `b` being row `2b`.
        let own = trie_height(shape.columns) + trie_height(shape.rows) + 3;
        Self { side: cell_side(size), top: 2 * own - 4, row_width: 4 * slots, shape }
    }

    /// The column and row of the picture at the top left of the cell of
    /// the pixel at `column` and `row` of the display.
    #[must_use]
    pub fn cell(&self, column: u32, row: u32) -> (u64, u32) {
        let left = u64::from(row) * self.row_width + 4 + u64::from(column) * u64::from(self.side);
        (left, self.top)
    }

    /// Where the cells of `row` of the display are in the picture, less
    /// where they are on the screen, across and down: every pixel of that
    /// row of the screen is as far as this from its place in the picture.
    #[must_use]
    pub fn row_offset(&self, row: u32) -> (f64, f64) {
        let (left, top) = self.cell(0, row);
        (left as f64, f64::from(top) - f64::from(row) * f64::from(self.side))
    }
}

/// The height of the trie of `count` cells: halved, less its root, until
/// one is left.
fn trie_height(count: u32) -> u32 {
    let mut height = 0;
    let mut size = count;
    while size > 1 {
        size = (size - 1).div_ceil(2);
        height += 1;
    }
    height
}

#[cfg(test)]
mod tests {
    use lambda_diagram::{Bitmap, Column, Pixel, PixelLimit, Row, draw};
    use lambda_library::Encoding;
    use lambda_library::components::display::grid::{Canvas, Display, screen};
    use lambda_library::components::display::pixel::Binary;
    use lambda_term::TermStore;

    use super::*;

    #[test]
    fn a_ribbon_puts_every_cell_where_the_library_cuts_it_from() {
        for (k, columns, rows) in [(2, 1, 1), (2, 3, 2), (3, 5, 3), (4, 2, 5), (2, 9, 4)] {
            let size = PixelSize::new(k).unwrap();
            let binary = Binary::new(size);
            let shape = Shape { columns, rows };
            // A pattern in which no two neighbours agree everywhere.
            let shades = (0..shape.pixels()).map(|index| binary.shade(index % 3 != 1)).collect();
            let canvas = Canvas::new(shape, shades).unwrap();
            let mut store = TermStore::new();
            let term = Display::encode(&canvas, &mut store).term();
            let picture = draw(&store, term).unwrap();
            let cut = screen(&picture, size, shape, PixelLimit::DEFAULT).unwrap();
            let ribbon = Ribbon::new(size, shape);
            assert_eq!(ribbon.side, cell_side(size));
            assert_eq!(
                u64::from(picture.dimensions().width.get()),
                u64::from(rows) * ribbon.row_width - 1,
                "{k} {columns}x{rows}"
            );
            for row in 0..rows {
                let (across, down) = ribbon.row_offset(row);
                for y in row * ribbon.side..(row + 1) * ribbon.side {
                    for x in 0..columns * ribbon.side {
                        let from = (x as f64 + across, f64::from(y) + down);
                        let lit = |bitmap: &Bitmap, (x, y): (u32, u32)| {
                            bitmap.get(Column::new(x), Row::new(y)).is_some_and(Pixel::is_lit)
                        };
                        assert_eq!(
                            lit(&picture, (from.0 as u32, from.1 as u32)),
                            lit(&cut, (x, y)),
                            "{k} {columns}x{rows} at {x},{y}"
                        );
                    }
                }
            }
            // Something of every row is lit, so the comparison says
            // something.
            assert!((0..rows).all(|row| {
                (row * ribbon.side..(row + 1) * ribbon.side).any(|y| {
                    (0..columns * ribbon.side)
                        .any(|x| cut.get(Column::new(x), Row::new(y)).is_some_and(Pixel::is_lit))
                })
            }));
        }
    }
}
