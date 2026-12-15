//! Where a display's screen lies in its picture.
//!
//! A display's diagram lays its rows of pixels out one after another, a
//! ribbon far wider than high, and every pixel's cell is a square of that
//! ribbon; its screen is those squares cut out and put in the display's
//! columns and rows ([`screen`](lambda_library::components::display::grid::screen)).
//! A [`Ribbon`] says where each row of the screen is in the ribbon, so
//! that a film can show the one turning into the other. The geometry is
//! the library's ([`cell_origin`]).

use lambda_library::components::display::grid::{Position, Shape, cell_origin, cell_side};
use lambda_library::components::display::pixel::PixelSize;

/// Where the cells of a display's screen lie in its picture.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Ribbon {
    /// The size of the display's pixels.
    pub size: PixelSize,
    /// The display's columns and rows of pixels.
    pub shape: Shape,
}

impl Ribbon {
    /// The side of a pixel's cell, in pixels of the picture.
    #[must_use]
    pub fn side(&self) -> u32 {
        cell_side(self.size)
    }

    /// Where the cells of `row` of the display are in the picture, less
    /// where they are on the screen, across and down: every pixel of that
    /// row of the screen is as far as this from its place in the picture.
    ///
    /// # Panics
    ///
    /// Panics if `row` is not a row of the display, or if its cells lie
    /// past the columns a picture can have, as no drawn display's do.
    #[must_use]
    pub fn row_offset(&self, row: u32) -> (f64, f64) {
        let origin = cell_origin(self.size, self.shape, Position { column: 0, row })
            .expect("the cells of a display that can be drawn");
        let down = f64::from(origin.row.get()) - f64::from(row) * f64::from(self.side());
        (f64::from(origin.column.get()), down)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_of_the_screen_lies_where_its_first_cell_begins_in_the_picture() {
        let size = PixelSize::new(3).unwrap();
        let shape = Shape { columns: 5, rows: 3 };
        let ribbon = Ribbon { size, shape };
        for row in 0..shape.rows {
            for column in 0..shape.columns {
                let origin = cell_origin(size, shape, Position { column, row }).unwrap();
                // The screen's pixel at the top left of the cell, moved by
                // its row's offset, is the cell's origin in the picture.
                let (across, down) = ribbon.row_offset(row);
                let side = f64::from(ribbon.side());
                assert_eq!(
                    (f64::from(column) * side + across, f64::from(row) * side + down),
                    (f64::from(origin.column.get()), f64::from(origin.row.get())),
                    "{column},{row}"
                );
            }
        }
    }
}
