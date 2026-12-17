//! The picture as a grid of characters, painted from its lines.

use super::geometry::Geometry;

/// One cell of the character grid: one pixel column of one band.
///
/// A band has an upper and a lower row of pixels, and a cell says which of
/// its two pixels are lit.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cell {
    /// Nothing passes here: neither pixel is lit.
    Blank,
    /// A horizontal line passes here, the line of an abstraction or the link
    /// of an application, and no vertical one: the lower pixel is lit.
    Underscore,
    /// A vertical line passes here, whether a horizontal one crosses it or
    /// not: both pixels are lit.
    Bar,
}

impl Cell {
    /// The cell where a horizontal line passes or not, and a vertical line
    /// passes or not. A vertical line shows as a bar, also where it crosses
    /// a horizontal one.
    const fn showing(horizontal: bool, vertical: bool) -> Self {
        match (horizontal, vertical) {
            (_, true) => Self::Bar,
            (true, false) => Self::Underscore,
            (false, false) => Self::Blank,
        }
    }

    /// The character of the cell in the notation of Tromp's program: `' '`,
    /// `'_'` or `'|'`.
    #[must_use]
    pub const fn character(self) -> char {
        match self {
            Self::Blank => ' ',
            Self::Underscore => '_',
            Self::Bar => '|',
        }
    }

    /// Whether the upper pixel of the cell is lit.
    const fn lights_upper_pixel(self) -> bool {
        match self {
            Self::Blank | Self::Underscore => false,
            Self::Bar => true,
        }
    }

    /// Whether the lower pixel of the cell is lit.
    const fn lights_lower_pixel(self) -> bool {
        match self {
            Self::Blank => false,
            Self::Underscore | Self::Bar => true,
        }
    }
}

/// The picture of a term as rows of cells, one row for each band.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CharacterGrid {
    rows: Vec<Vec<Cell>>,
}

impl CharacterGrid {
    /// Paints the lines of `geometry`: every cell shows what passes through
    /// it, whatever order the lines come in.
    pub(super) fn painted(geometry: &Geometry) -> Self {
        let nothing = vec![vec![false; geometry.columns]; geometry.bands];
        let mut horizontal = nothing.clone();
        for line in &geometry.horizontal_lines {
            for column in line.columns.clone() {
                horizontal[line.band][column] = true;
            }
        }
        let mut vertical = nothing;
        for line in &geometry.vertical_lines {
            for band in line.bands.clone() {
                vertical[band][line.column] = true;
            }
        }
        let rows = (horizontal.iter().zip(&vertical))
            .map(|(horizontal, vertical)| {
                (horizontal.iter().zip(vertical))
                    .map(|(&horizontal, &vertical)| Cell::showing(horizontal, vertical))
                    .collect()
            })
            .collect();
        Self { rows }
    }

    /// The rows of cells, from the top. All rows are equally long: as long
    /// as the picture is wide.
    #[must_use]
    pub fn rows(&self) -> &[Vec<Cell>] {
        &self.rows
    }

    /// The grid as text: one line for each row, each ending in `'\n'`, at
    /// the full width of the picture.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut text = String::new();
        for row in &self.rows {
            text.extend(row.iter().map(|&cell| cell.character()));
            text.push('\n');
        }
        text
    }

    /// The pixels of the picture, in rows from the top, `true` for a lit
    /// pixel.
    ///
    /// Every row of cells gives an upper and a lower row of pixels, except
    /// the first: band 0 holds the outermost line and has nothing above it,
    /// so it gives only its lower row.
    #[must_use]
    pub fn to_pixels(&self) -> Vec<Vec<bool>> {
        let mut pixels = Vec::new();
        for (band, row) in self.rows.iter().enumerate() {
            if band > 0 {
                pixels.push(row.iter().map(|&cell| cell.lights_upper_pixel()).collect());
            }
            pixels.push(row.iter().map(|&cell| cell.lights_lower_pixel()).collect());
        }
        pixels
    }
}
