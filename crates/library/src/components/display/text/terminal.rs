//! A terminal: a display cut into cells of a font's size, and the term
//! that says how.

use std::fmt;
use std::rc::Rc;

use lambda_term::{Importer, Index, Node, NodeLimit, TermId, TermStore};

use super::build::{Scope, Terms};
use super::font::{GlyphSet, font_term};
use super::glyph::GlyphSize;
use crate::components::display::grid::{Canvas, Column, Display, Path, Row, Shape, trie};
use crate::components::display::pixel::{Binary, Pixel};
use crate::components::text::token::TooManyNodes;
use crate::encoding::{DecodeError, Encoding, Found};
use crate::reference::Specified;
use crate::typed::{List, Signature, TermType, Typed};

/// A display of text: `cells` of the font's size, as many columns and rows
/// as the shape says, a glyph's lit pixels drawn on and the rest off.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TextLayout {
    glyphs: Rc<GlyphSet>,
    cells: Shape,
    binary: Binary,
}

/// A layout that cannot be made.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TextLayoutError {
    /// No cell: a terminal has a column and a row at least.
    NoCells,
    /// More pixels a side than a display can count.
    TooLarge {
        /// The cells asked for.
        cells: Shape,
        /// The size of a cell.
        cell: GlyphSize,
    },
}

impl fmt::Display for TextLayoutError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoCells => write!(formatter, "a terminal has a column and a row at least"),
            Self::TooLarge { cells, cell } => write!(
                formatter,
                "{} × {} cells of {cell} are more pixels a side than a display counts",
                cells.columns, cells.rows
            ),
        }
    }
}

impl std::error::Error for TextLayoutError {}

impl TextLayout {
    /// The terminal of `cells` in the font `glyphs`, drawn in `binary`.
    ///
    /// # Errors
    ///
    /// Fails if there is no cell, or more pixels a side than a `u32`.
    pub fn new(
        glyphs: Rc<GlyphSet>,
        cells: Shape,
        binary: Binary,
    ) -> Result<Self, TextLayoutError> {
        if cells.columns == 0 || cells.rows == 0 {
            return Err(TextLayoutError::NoCells);
        }
        let cell = glyphs.size();
        if cells.columns.checked_mul(cell.width()).is_none()
            || cells.rows.checked_mul(cell.height()).is_none()
        {
            return Err(TextLayoutError::TooLarge { cells, cell });
        }
        Ok(Self { glyphs, cells, binary })
    }

    /// The font.
    #[must_use]
    pub const fn glyphs(&self) -> &Rc<GlyphSet> {
        &self.glyphs
    }

    /// The cells: columns and rows of characters.
    #[must_use]
    pub const fn cells(&self) -> Shape {
        self.cells
    }

    /// The pixels drawn.
    #[must_use]
    pub const fn binary(&self) -> Binary {
        self.binary
    }

    /// The size of a cell, the font's.
    #[must_use]
    pub fn cell(&self) -> GlyphSize {
        self.glyphs.size()
    }

    /// The shape of the display, in pixels.
    #[must_use]
    pub fn shape(&self) -> Shape {
        geometry(self.cells, self.cell())
    }

    /// The display with nothing written.
    #[must_use]
    pub fn blank(&self) -> Canvas {
        Canvas::filled(self.shape(), self.binary.off()).expect("a terminal has a pixel")
    }

    /// The term of the terminal, as [`Terminal`] describes, with the
    /// layout as its meaning.
    ///
    /// # Errors
    ///
    /// Fails with [`TooManyNodes`], having made nothing, if the font's term
    /// would take more nodes than `limit`
    /// ([`GlyphSet::term_nodes`]). The rest grows with the sides of the
    /// display, as its native canvas does.
    pub fn term(
        self: &Rc<Self>,
        store: &mut TermStore,
        limit: NodeLimit,
    ) -> Result<Specified<Terminal>, TooManyNodes> {
        let font = font_term(&self.glyphs, store, limit)?;
        let (cells, cell) = (self.cells, self.cell());
        let columns: Vec<Vec<Path>> =
            (0..cells.columns).map(|column| column_paths(cells, cell, column)).collect();
        let rows: Vec<Vec<Path>> = (0..cells.rows).map(|row| row_paths(cells, cell, row)).collect();
        let fields = [
            <List<CellColumn>>::encode(&columns, store).term(),
            <List<CellRow>>::encode(&rows, store).term(),
            Pixel::encode(&self.binary.on(), store).term(),
            Pixel::encode(&self.binary.off(), store).term(),
            Display::encode(&self.blank(), store).term(),
            scroll(store, self.shape().rows, cell.height()),
            font.term().term(),
        ];
        let selector = store.var(Index::ZERO);
        let body = store.app_many(selector, fields);
        Ok(Specified::new(Typed::assume(store.abs(body)), Rc::clone(self)))
    }
}

impl fmt::Display for TextLayout {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} × {} cells of {}, {}",
            self.cells.columns,
            self.cells.rows,
            self.cell(),
            self.binary.size()
        )
    }
}

/// The pixels of `cells` of `cell`.
pub(super) fn geometry(cells: Shape, cell: GlyphSize) -> Shape {
    Shape { columns: cells.columns * cell.width(), rows: cells.rows * cell.height() }
}

/// The paths to the pixel columns of the cells' `column`.
pub(super) fn column_paths(cells: Shape, cell: GlyphSize, column: u32) -> Vec<Path> {
    let shape = geometry(cells, cell);
    (0..cell.width())
        .map(|offset| {
            Path::to(column * cell.width() + offset, shape.columns)
                .expect("a column of the display")
        })
        .collect()
}

/// The paths to the pixel rows of the cells' `row`.
pub(super) fn row_paths(cells: Shape, cell: GlyphSize, row: u32) -> Vec<Path> {
    let shape = geometry(cells, cell);
    (0..cell.height())
        .map(|offset| {
            Path::to(row * cell.height() + offset, shape.rows).expect("a row of the display")
        })
        .collect()
}

/// A terminal as a term, `λs. s COLUMNS ROWS ON OFF BLANK SCROLL FONT`:
///
/// * `COLUMNS` and `ROWS`, the [`List`]s of the cells' columns and rows, a
///   [`CellColumn`] and a [`CellRow`] each, in order;
/// * the [`Pixel`]s `ON` and `OFF`;
/// * `BLANK`, the [`Display`] with nothing written;
/// * `SCROLL`, which takes the blank display, the root of a display and
///   the trie of its rows, and gives the trie with every row moved up by a
///   cell's height and blank rows below: each node of the old trie taken
///   apart once, each of the new one built once, a cell's binders made as
///   many as its new place needs;
/// * the [`Font`](super::Font).
///
/// The native value is the [`TextLayout`], shared; the term is made by
/// [`TextLayout::term`] and not decoded.
pub struct Terminal(());

impl TermType for Terminal {
    type Value = Rc<TextLayout>;

    fn signature() -> Signature {
        Signature::named("Terminal")
    }
}

/// The pixel columns of a cell as a term: the tuple `λk. k c₀ … c_{w−1}`
/// of their [`Column`] lenses, from the left.
pub struct CellColumn(());

/// The pixel rows of a cell as a term: the tuple `λk. k r₀ … r_{h−1}` of
/// their [`Row`] lenses, from the top.
pub struct CellRow(());

macro_rules! cell_type {
    ($type:ident, $lens:ident, $name:literal) => {
        impl TermType for $type {
            type Value = Vec<Path>;

            fn signature() -> Signature {
                Signature::named($name)
            }
        }

        /// Written as the tuple of the lenses. Read back by its form, then
        /// built again and compared.
        impl Encoding for $type {
            fn encode(paths: &Vec<Path>, store: &mut TermStore) -> Typed<Self> {
                let lenses: Vec<TermId> =
                    paths.iter().map(|path| $lens::encode(path, store).term()).collect();
                let selector = store.var(Index::ZERO);
                let body = store.app_many(selector, lenses);
                Typed::assume(store.abs(body))
            }

            fn decode(store: &TermStore, term: TermId) -> Result<Vec<Path>, DecodeError> {
                let error = |at: TermId| DecodeError::new(Self::signature(), Found::Body, at);
                let Node::Abs(mut body) = store.node(term) else {
                    return Err(DecodeError::new(
                        Self::signature(),
                        Found::Binders { expected: 1, found: 0 },
                        term,
                    ));
                };
                let mut lenses = Vec::new();
                while let Node::App(function, argument) = store.node(body) {
                    lenses.push(argument);
                    body = function;
                }
                lenses.reverse();
                if store.node(body) != Node::Var(Index::ZERO) || lenses.is_empty() {
                    return Err(error(term));
                }
                let paths = lenses
                    .iter()
                    .map(|&lens| $lens::decode(store, lens))
                    .collect::<Result<Vec<Path>, DecodeError>>()?;
                let mut scratch = TermStore::new();
                let canonical = Self::encode(&paths, &mut scratch).term();
                let copy = Importer::new().import(store, term, &mut scratch);
                if copy == canonical { Ok(paths) } else { Err(error(term)) }
            }
        }
    };
}

cell_type!(CellColumn, Column, "CellColumn");
cell_type!(CellRow, Row, "CellRow");

/// `SCROLL` for a display of `rows` pixel rows, moved up by `shift`.
///
/// ```text
/// λblank root trie. blank root (λb …. trie (λx₀ t₁ t₂. t₁ (λx₁ … BUILD)))
/// ```
///
/// The blank display's first row `b` is the blank row; then every node of
/// the old trie is taken apart in pre-order, `x_j` its row in the binders
/// of its level. The new trie has at row `y` the old row `y + shift`, or
/// the blank row past the last, put in the binders of its new level:
/// itself where the levels hold as many, `λ^b. x I … I` elsewhere.
pub(super) fn scroll(store: &mut TermStore, rows: u32, shift: u32) -> TermId {
    let nodes = trie::nodes(rows as usize);
    let deepest = trie::height(rows as usize);
    let fields =
        |node: &trie::Node| 1 + u32::from(node.first.is_some()) + u32::from(node.second.is_some());
    let mut terms = Terms::new(store);
    let (blank, root, old) = (0, 1, 2);
    let blank_row = 3;
    // Where each node's row is bound when the old trie is taken apart, and
    // where each node's own trie is bound: the old root by `trie`, every
    // other one by its parent.
    let mut starts = Vec::with_capacity(nodes.len());
    let mut tries = vec![old; nodes.len()];
    let mut next = 3 + fields(&nodes[0]);
    for node in &nodes {
        starts.push(next);
        if let Some(first) = node.first {
            tries[first] = next + 1;
        }
        if let Some(second) = node.second {
            tries[second] = next + 2;
        }
        next += fields(node);
    }
    let base = next;
    // The new trie, its deepest nodes first.
    let mut built: Vec<Option<TermId>> = vec![None; nodes.len()];
    for y in (0..nodes.len()).rev() {
        let node = &nodes[y];
        let inside = Scope::new(base + node.level + 1);
        let binders = deepest - node.level;
        let source = y + shift as usize;
        let (position, held) = if source < nodes.len() {
            (starts[source], deepest - nodes[source].level)
        } else {
            (blank_row, deepest)
        };
        let cell = if held == binders {
            terms.var(&inside, position)
        } else {
            let wrapped = inside.under(binders);
            let variable = terms.var(&wrapped, position);
            let identities: Vec<TermId> = (0..held).map(|_| terms.identity()).collect();
            let unwrapped = terms.apply(variable, &identities);
            terms.lambdas(binders as usize, unwrapped)
        };
        let selector = terms.var(&inside, inside.last());
        let mut arguments = vec![cell];
        arguments.extend(
            [node.first, node.second]
                .into_iter()
                .flatten()
                .map(|child| built[child].expect("a child comes after its parent in pre-order")),
        );
        let body = terms.apply(selector, &arguments);
        built[y] = Some(terms.lambdas(1, body));
    }
    let mut body = built[0].expect("a display has a row");
    // The old trie taken apart, the last node innermost.
    for (index, node) in nodes.iter().enumerate().rev() {
        let scope = Scope::new(starts[index]);
        let held = terms.lambdas(fields(node) as usize, body);
        let trie = terms.var(&scope, tries[index]);
        body = terms.apply(trie, &[held]);
    }
    let first = terms.lambdas(fields(&nodes[0]) as usize, body);
    let scope = Scope::new(3);
    let (blank, root) = (terms.var(&scope, blank), terms.var(&scope, root));
    let body = terms.apply(blank, &[root, first]);
    terms.lambdas(3, body)
}
