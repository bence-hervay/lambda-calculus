//! A terminal: a display cut into cells of a font's size, and the term
//! that says how.

use std::fmt;
use std::rc::Rc;

use lambda_term::{Importer, Index, Node, NodeLimit, TermId, TermStore};

use super::build::{Scope, Terms};
use super::font::{GlyphSet, font_term};
use super::glyph::GlyphSize;
use crate::components::display::grid::{Canvas, Column, Display, Path, Row, Shape, trie};
use crate::components::display::pixel::{Binary, Pixel, PixelSize};
use crate::components::text::token::TooManyNodes;
use crate::encoding::{DecodeError, Encoding, Found};
use crate::reference::Specified;
use crate::typed::{List, Signature, TermType, Typed};

/// Blank rows of pixels below every row of text, beyond the rows of the
/// glyphs themselves.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Leading(pub u32);

/// A display of text: `cells` as many columns and rows as the shape says,
/// each as wide as the font's glyphs and as high as a glyph and the
/// [`Leading`], a glyph's lit pixels drawn on and the rest off.
///
/// The [default](Self::default) is the terminal the generation loop
/// writes in: 40 × 12 cells of unscii-8 ([`GlyphSet::unscii_8`]), one blank
/// row of leading, in the [`Binary`] pixels of size 4. unscii-8's
/// printable ASCII glyphs light rows 0 to 6 of their eight and leave row 7
/// blank, but for the descenders of `, ; _ g j p q y`; so one row of
/// leading leaves two blank rows between the rows of ordinary text, and one
/// below a descender that stands over a capital or an ascender.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TextLayout {
    glyphs: Rc<GlyphSet>,
    cells: Shape,
    leading: Leading,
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
    /// The cells of the default terminal.
    pub const DEFAULT_CELLS: Shape = Shape { columns: 40, rows: 12 };

    /// The leading of the default terminal: one blank row.
    pub const DEFAULT_LEADING: Leading = Leading(1);

    /// The pixels of the default terminal: the binary pair of size 4,
    /// depth 2, the smallest at which text reads as well as at larger
    /// sizes.
    pub const DEFAULT_BINARY: Binary = match PixelSize::new(4) {
        Ok(size) => Binary::new(size),
        Err(_) => panic!("4 is a pixel size"),
    };

    /// The terminal of `cells` in the font `glyphs`, `leading` blank rows
    /// below every row of text, drawn in `binary`.
    ///
    /// # Errors
    ///
    /// Fails if there is no cell, or more pixels a side than a `u32`.
    pub fn new(
        glyphs: Rc<GlyphSet>,
        cells: Shape,
        leading: Leading,
        binary: Binary,
    ) -> Result<Self, TextLayoutError> {
        if cells.columns == 0 || cells.rows == 0 {
            return Err(TextLayoutError::NoCells);
        }
        let cell = glyphs.size();
        let line = cell.height().checked_add(leading.0);
        if cells.columns.checked_mul(cell.width()).is_none()
            || line.and_then(|line| cells.rows.checked_mul(line)).is_none()
        {
            return Err(TextLayoutError::TooLarge { cells, cell });
        }
        Ok(Self { glyphs, cells, leading, binary })
    }

    /// The default terminal with `cells`: unscii-8, the default leading
    /// and pixels.
    ///
    /// # Errors
    ///
    /// Fails if there is no cell, or more pixels a side than a `u32`.
    pub fn unscii_8(cells: Shape) -> Result<Self, TextLayoutError> {
        Self::new(Rc::new(GlyphSet::unscii_8()), cells, Self::DEFAULT_LEADING, Self::DEFAULT_BINARY)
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

    /// The blank rows below every row of text.
    #[must_use]
    pub const fn leading(&self) -> Leading {
        self.leading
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
        geometry(self.cells, self.cell(), self.leading)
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
        let (cells, cell, leading) = (self.cells, self.cell(), self.leading);
        let columns: Vec<Vec<Path>> =
            (0..cells.columns).map(|column| column_paths(cells, cell, leading, column)).collect();
        let rows: Vec<Vec<Path>> =
            (0..cells.rows).map(|row| row_paths(cells, cell, leading, row)).collect();
        let fields = [
            <List<CellColumn>>::encode(&columns, store).term(),
            <List<CellRow>>::encode(&rows, store).term(),
            Pixel::encode(&self.binary.on(), store).term(),
            Pixel::encode(&self.binary.off(), store).term(),
            Display::encode(&self.blank(), store).term(),
            scroll(store, self.shape(), cell.height() + leading.0),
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
            "{} × {} cells of {}, {} blank rows below each, {}",
            self.cells.columns,
            self.cells.rows,
            self.cell(),
            self.leading.0,
            self.binary.size()
        )
    }
}

/// The pixels of `cells` of `cell`, `leading` blank rows below each row.
pub(super) fn geometry(cells: Shape, cell: GlyphSize, leading: Leading) -> Shape {
    Shape { columns: cells.columns * cell.width(), rows: cells.rows * (cell.height() + leading.0) }
}

/// The paths to the pixel columns of the cells' `column`.
pub(super) fn column_paths(
    cells: Shape,
    cell: GlyphSize,
    leading: Leading,
    column: u32,
) -> Vec<Path> {
    let shape = geometry(cells, cell, leading);
    (0..cell.width())
        .map(|offset| {
            Path::to(column * cell.width() + offset, shape.columns)
                .expect("a column of the display")
        })
        .collect()
}

/// The paths to the pixel rows of the glyphs of the cells' `row`: the
/// first rows of the row, the leading below them left out.
pub(super) fn row_paths(cells: Shape, cell: GlyphSize, leading: Leading, row: u32) -> Vec<Path> {
    let shape = geometry(cells, cell, leading);
    let line = cell.height() + leading.0;
    (0..cell.height())
        .map(|offset| Path::to(row * line + offset, shape.rows).expect("a row of the display"))
        .collect()
}

/// A terminal as a term, `λs. s COLUMNS ROWS ON OFF BLANK SCROLL FONT`:
///
/// * `COLUMNS` and `ROWS`, the [`List`]s of the cells' columns and rows, a
///   [`CellColumn`] and a [`CellRow`] each, in order;
/// * the [`Pixel`]s `ON` and `OFF`;
/// * `BLANK`, the [`Display`] with nothing written;
/// * `SCROLL`, which takes the blank display, a display and a
///   continuation, and hands it the display with every row moved up by a
///   row of text, its glyphs and leading, and blank rows below: each node
///   of the old trie taken apart once, each of the new one built once, a
///   cell's binders made as many as its new place needs;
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

/// `SCROLL` for a display of `shape`, its rows moved up by `shift`.
///
/// ```text
/// λblank trie k. blank (λb …. trie (λx₀ t₁ t₂. t₁ (λx₁ … FORCE (k BUILD))))
/// ```
///
/// The blank display's first row `b` is the blank row; then every node of
/// the old trie is taken apart in pre-order, `x_j` its row in the binders
/// of its level. The new trie has at row `y` the old row `y + shift`, or
/// the blank row past the last, put in the binders of its new level: itself
/// where the levels hold as many, `λ^b. x` where the new one holds more.
/// Where it holds fewer, the row is first taken out of its binders and
/// made a value, `(λr. r (λ^a. …)) (x I … I)`, its root node taken apart
/// and dropped, so that `λ^b. r` holds the row and not a computation of it:
/// the trie handed to `k` is built of values.
pub(super) fn scroll(store: &mut TermStore, shape: Shape, shift: u32) -> TermId {
    let rows = shape.rows;
    let nodes = trie::nodes(rows as usize);
    let deepest = trie::height(rows as usize);
    let fields =
        |node: &trie::Node| 1 + u32::from(node.first.is_some()) + u32::from(node.second.is_some());
    let row_fields = fields(&trie::nodes(shape.columns as usize)[0]);
    let mut terms = Terms::new(store);
    let (blank, old, next) = (0, 1, 2);
    let blank_row = 3;
    // Where each node's row is bound when the old trie is taken apart, and
    // where each node's own trie is bound: the old root by `trie`, every
    // other one by its parent.
    let mut starts = Vec::with_capacity(nodes.len());
    let mut tries = vec![old; nodes.len()];
    let mut position = 3 + fields(&nodes[0]);
    for node in &nodes {
        starts.push(position);
        if let Some(first) = node.first {
            tries[first] = position + 1;
        }
        if let Some(second) = node.second {
            tries[second] = position + 2;
        }
        position += fields(node);
    }
    // Every new row: where its old row is bound, in how many binders, and
    // the binders it needs.
    let moved: Vec<(u32, u32, u32)> = (0..nodes.len())
        .map(|y| {
            let source = y + shift as usize;
            let (place, held) = if source < nodes.len() {
                (starts[source], deepest - nodes[source].level)
            } else {
                (blank_row, deepest)
            };
            (place, held, deepest - nodes[y].level)
        })
        .collect();
    // The rows to be taken out of more binders than their place keeps,
    // each bound to a value `r` in turn.
    let mut values = vec![None; nodes.len()];
    let mut forces = Vec::new();
    for (y, &(place, held, binders)) in moved.iter().enumerate() {
        if held > binders {
            values[y] = Some(position);
            forces.push((position, place, held));
            position += 1 + row_fields;
        }
    }
    let base = position;
    // The new trie, its deepest nodes first.
    let mut built: Vec<Option<TermId>> = vec![None; nodes.len()];
    for y in (0..nodes.len()).rev() {
        let node = &nodes[y];
        let inside = Scope::new(base + node.level + 1);
        let (place, held, binders) = moved[y];
        let cell = match values[y] {
            Some(value) => {
                let wrapped = inside.under(binders);
                let variable = terms.var(&wrapped, value);
                terms.lambdas(binders as usize, variable)
            }
            None => {
                let wrapped = inside.under(binders - held);
                let variable = terms.var(&wrapped, place);
                terms.lambdas((binders - held) as usize, variable)
            }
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
    let trie = built[0].expect("a display has a row");
    let handed = terms.var(&Scope::new(base), next);
    let mut body = terms.apply(handed, &[trie]);
    // The rows made values, the last innermost.
    for &(value, place, held) in forces.iter().rev() {
        let scope = Scope::new(value);
        let dropped = terms.lambdas(row_fields as usize, body);
        let row = terms.var(&scope.under(1), value);
        let taken = terms.apply(row, &[dropped]);
        let function = terms.lambdas(1, taken);
        let wrapped = terms.var(&scope, place);
        let identities: Vec<TermId> = (0..held).map(|_| terms.identity()).collect();
        let unwrapped = terms.apply(wrapped, &identities);
        body = terms.apply(function, &[unwrapped]);
    }
    // The old trie taken apart, the last node innermost.
    for (index, node) in nodes.iter().enumerate().rev() {
        let scope = Scope::new(starts[index]);
        let held = terms.lambdas(fields(node) as usize, body);
        let trie = terms.var(&scope, tries[index]);
        body = terms.apply(trie, &[held]);
    }
    let first = terms.lambdas(fields(&nodes[0]) as usize, body);
    let scope = Scope::new(3);
    let blank = terms.var(&scope, blank);
    let body = terms.apply(blank, &[first]);
    terms.lambdas(3, body)
}

/// The default terminal: [`TextLayout::DEFAULT_CELLS`] of unscii-8, as
/// [`TextLayout::unscii_8`] makes it.
impl Default for TextLayout {
    fn default() -> Self {
        Self::unscii_8(Self::DEFAULT_CELLS).expect("the default terminal has cells")
    }
}
