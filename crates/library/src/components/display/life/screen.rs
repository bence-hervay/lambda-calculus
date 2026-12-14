//! How a board of the Game of Life is laid out on a display, and the term
//! that says so.

use std::fmt;

use lambda_term::{Importer, Index, Node, TermId, TermStore};

use crate::components::automaton::life::Board;
use crate::components::display::grid::{Canvas, Column, Display, Path, Position, Row, Shape};
use crate::components::display::pixel::{Binary, Pixel, PixelSize, Shade};
use crate::encoding::{DecodeError, Encoding, Found};
use crate::reference::{Sampled, Specified};
use crate::typed::{List, Signature, TermType, Typed};

/// How a board is laid out on a display: a square of `side` pixels a side,
/// a pixel a cell, the shade of a live cell and the shade of a dead one,
/// both of one size.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Layout {
    side: u32,
    alive: Shade,
    dead: Shade,
}

/// A layout that cannot be made.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LayoutError {
    /// A side of no cells: a display has at least one pixel.
    NoCells,
    /// Shades of two sizes, which no display holds together.
    MixedSizes {
        /// The size of the live cell's shade.
        alive: PixelSize,
        /// The size of the dead cell's shade.
        dead: PixelSize,
    },
}

impl fmt::Display for LayoutError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoCells => write!(formatter, "a layout has at least one cell a side"),
            Self::MixedSizes { alive, dead } => write!(
                formatter,
                "the live cell's shade is of size {alive} and the dead cell's of size {dead}"
            ),
        }
    }
}

impl std::error::Error for LayoutError {}

impl Layout {
    /// The layout of `side` cells a side, live cells `alive` and dead ones
    /// `dead`.
    ///
    /// # Errors
    ///
    /// Fails if the side is zero or the shades are of two sizes.
    pub fn new(side: u32, alive: Shade, dead: Shade) -> Result<Self, LayoutError> {
        if side == 0 {
            return Err(LayoutError::NoCells);
        }
        if alive.size() != dead.size() {
            return Err(LayoutError::MixedSizes { alive: alive.size(), dead: dead.size() });
        }
        Ok(Self { side, alive, dead })
    }

    /// The layout of `side` cells a side in the pixels of most contrast:
    /// live cells on, dead ones off.
    ///
    /// # Errors
    ///
    /// Fails if the side is zero.
    pub fn binary(side: u32, binary: Binary) -> Result<Self, LayoutError> {
        Self::new(side, binary.on(), binary.off())
    }

    /// The cells a side.
    #[must_use]
    pub const fn side(self) -> u32 {
        self.side
    }

    /// The shade of a live cell.
    #[must_use]
    pub const fn alive(self) -> Shade {
        self.alive
    }

    /// The shade of a dead cell.
    #[must_use]
    pub const fn dead(self) -> Shade {
        self.dead
    }

    /// The shape of the display.
    #[must_use]
    pub const fn shape(self) -> Shape {
        Shape { columns: self.side, rows: self.side }
    }

    /// The display with every cell dead.
    #[must_use]
    pub fn blank(self) -> Canvas {
        Canvas::filled(self.shape(), self.dead).expect("a layout has a cell and one size")
    }

    /// The display showing `board`, or `None` if the board is not as wide as
    /// the layout: the meaning of `display_life_show`.
    #[must_use]
    pub fn shown(self, board: &Board) -> Option<Canvas> {
        if board.rows().len() != self.side as usize {
            return None;
        }
        let mut canvas = self.blank();
        for (row, cells) in (0..).zip(board.rows()) {
            for (column, &alive) in (0..).zip(cells) {
                if alive {
                    canvas.set(Position { column, row }, self.alive).ok()?;
                }
            }
        }
        Some(canvas)
    }

    /// The paths to every column, or every row: one a cell of a side.
    fn paths(self) -> Vec<Path> {
        (0..self.side)
            .map(|index| Path::to(index, self.side).expect("a place on the layout"))
            .collect()
    }
}

impl fmt::Display for Layout {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} × {}, alive {}, dead {}", self.side, self.side, self.alive, self.dead)
    }
}

/// A [`Layout`] as a term, `λs. s COLUMNS ROWS ALIVE DEAD BLANK`: the
/// [`List`]s of the lenses of the display's columns and rows, in order, the
/// [`Pixel`]s of a live and a dead cell, and the [`Display`] with every cell
/// dead.
pub struct Screen(());

impl TermType for Screen {
    type Value = Layout;

    fn signature() -> Signature {
        Signature::named("Screen")
    }
}

/// Written as [`Screen`] describes. Read back by its form, then built
/// again and compared: only the canonical term of a layout decodes.
impl Encoding for Screen {
    fn encode(layout: &Layout, store: &mut TermStore) -> Typed<Self> {
        let paths = layout.paths();
        let fields = [
            <List<Column>>::encode(&paths, store).term(),
            <List<Row>>::encode(&paths, store).term(),
            Pixel::encode(&layout.alive, store).term(),
            Pixel::encode(&layout.dead, store).term(),
            Display::encode(&layout.blank(), store).term(),
        ];
        let selector = store.var(Index::ZERO);
        let body = store.app_many(selector, fields);
        Typed::assume(store.abs(body))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Layout, DecodeError> {
        let error = |found, at: TermId| DecodeError::new(Self::signature(), found, at);
        let Node::Abs(mut body) = store.node(term) else {
            return Err(error(Found::Binders { expected: 1, found: 0 }, term));
        };
        let mut fields = Vec::new();
        while let Node::App(function, argument) = store.node(body) {
            fields.push(argument);
            body = function;
        }
        fields.reverse();
        if store.node(body) != Node::Var(Index::ZERO) || fields.len() != 5 {
            return Err(error(Found::Body, term));
        }
        let columns = <List<Column>>::decode(store, fields[0])?;
        let alive = Pixel::decode(store, fields[2])?;
        let dead = Pixel::decode(store, fields[3])?;
        let side = u32::try_from(columns.len()).map_err(|_| error(Found::Body, fields[0]))?;
        let layout = Layout::new(side, alive, dead).map_err(|_| error(Found::Body, term))?;
        let mut scratch = TermStore::new();
        let canonical = Self::encode(&layout, &mut scratch).term();
        let copy = Importer::new().import(store, term, &mut scratch);
        if copy == canonical { Ok(layout) } else { Err(error(Found::Body, term)) }
    }
}

/// Layouts of the sides of the boards a Life component is checked on, at
/// the smallest size: the binary pixels, and two shades of the ladder.
impl Sampled for Screen {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let Ok(size) = PixelSize::new(PixelSize::MIN) else { return Vec::new() };
        let ladder = size.ladder();
        let binary = Binary::new(size);
        let (on, off) = (binary.on(), binary.off());
        let middle = ladder[ladder.len() / 2];
        [(1, on, off), (2, on, off), (3, middle, off), (5, on, middle)]
            .into_iter()
            .filter_map(|(side, alive, dead)| Layout::new(side, alive, dead).ok())
            .map(|layout| Specified::value(layout, store))
            .collect()
    }
}
