//! A terminal on an interleaved display: text in a font's glyphs, its
//! cells cut from the columns of the display, and the term that says how.

use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;
use std::rc::Rc;

use lambda_term::{NodeLimit, TermStore};

use super::super::grid::{Path, Row, Shape};
use super::super::pixel::{Binary, PixelSize};
use super::super::text::build::Terms;
use super::super::text::font::build_with;
use super::super::text::{GlyphBitmap, GlyphSet, GlyphSize, Leading, TextLayout, TextLayoutError};
use super::bits::Bits;
use super::layout::{Cycles, Layout, LayoutError};
use super::pieces::{
    Rods, every_rod, list, patterns, program, record, row_handle, shift, state, template,
};
use super::term::Distinct;
use crate::components::text::token::TooManyNodes;
use crate::encoding::Encoding;
use crate::encoding::build::Nodes;
use crate::reference::Specified;
use crate::typed::{Signature, TermType, Typed};

/// Text on an interleaved display: `cells` in a font's glyphs, each as
/// wide as a glyph and as high as a glyph and the [`Leading`], on a
/// display of their pixels with `cycles` a pixel.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct InterleavedText {
    text: Rc<TextLayout>,
    layout: Layout,
}

/// Text that no interleaved display can show.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InterleavedTextError {
    /// The cells are no terminal.
    Text(TextLayoutError),
    /// Their pixels are no display.
    Layout(LayoutError),
}

impl fmt::Display for InterleavedTextError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text(error) => error.fmt(formatter),
            Self::Layout(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for InterleavedTextError {}

impl InterleavedText {
    /// The pixels of the [`TextLayout`] the page is kept in natively: the
    /// smallest binary pair, which no term of this display draws.
    pub(super) const BINARY: Binary = match PixelSize::new(PixelSize::MIN) {
        Ok(size) => Binary::new(size),
        Err(_) => panic!("the smallest size is a size"),
    };

    /// Text of `cells` in the font `glyphs`, `leading` blank rows below
    /// every row, on a display of `cycles` a pixel.
    ///
    /// # Errors
    ///
    /// Fails if there is no cell, or the display would be too large.
    pub fn new(
        glyphs: Rc<GlyphSet>,
        cells: Shape,
        leading: Leading,
        cycles: Cycles,
    ) -> Result<Self, InterleavedTextError> {
        let text = TextLayout::new(glyphs, cells, leading, Self::BINARY)
            .map_err(InterleavedTextError::Text)?;
        let layout = Layout::new(text.shape(), cycles).map_err(InterleavedTextError::Layout)?;
        Ok(Self { text: Rc::new(text), layout })
    }

    /// The cells, font and leading, as a text display's terminal has them.
    #[must_use]
    pub const fn text(&self) -> &Rc<TextLayout> {
        &self.text
    }

    /// The display's layout.
    #[must_use]
    pub const fn layout(&self) -> Layout {
        self.layout
    }

    /// The cells.
    #[must_use]
    pub fn cells(&self) -> Shape {
        self.text.cells()
    }

    /// The size of a cell, the font's.
    #[must_use]
    pub fn cell(&self) -> GlyphSize {
        self.text.cell()
    }

    /// The pixel rows of a row of text, its glyphs' and its leading.
    #[must_use]
    pub fn line(&self) -> u32 {
        self.cell().height() + self.text.leading().0
    }

    /// The paths to the cells' columns in the trie of a state.
    pub(super) fn column_paths(&self) -> Vec<Path> {
        let columns = self.cells().columns;
        (0..columns)
            .map(|column| Path::to(column, columns).expect("a column of the cells"))
            .collect()
    }

    /// The most nodes the terminal's term adds to a store: every piece
    /// counted once where it is shared by what it is, more often where it
    /// is shared only by being the same term.
    #[must_use]
    pub fn term_nodes(&self) -> u64 {
        let mut scratch = TermStore::new();
        for path in self.column_paths() {
            Row::encode(&path, &mut scratch);
        }
        // The lenses are counted in the scratch store, and stand for
        // themselves in the count of the rest.
        let mut count = Distinct(scratch.len() as u64);
        let lenses = vec![0; self.cells().columns as usize];
        build(self, &mut count, &lenses);
        count.0
    }

    /// The terminal's term, as [`InterleavedTerminal`] describes.
    ///
    /// # Errors
    ///
    /// Fails with [`TooManyNodes`], having made nothing, if the term would
    /// take more nodes than `limit` ([`term_nodes`](Self::term_nodes)):
    /// its rods grow with the rows of the display and its height in
    /// pixels, its template with the slots of every column.
    pub fn term(
        self: &Rc<Self>,
        store: &mut TermStore,
        limit: NodeLimit,
    ) -> Result<Specified<InterleavedTerminal>, TooManyNodes> {
        let nodes = self.term_nodes();
        if !limit.allows(nodes) {
            return Err(TooManyNodes {
                nodes: usize::try_from(nodes).unwrap_or(usize::MAX),
                limit,
            });
        }
        let lenses: Vec<_> =
            self.column_paths().iter().map(|path| Row::encode(path, store).term()).collect();
        let term = build(self, store, &lenses);
        Ok(Specified::new(Typed::assume(term), Rc::clone(self)))
    }
}

impl fmt::Display for InterleavedText {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (cells, cell) = (self.cells(), self.cell());
        write!(
            formatter,
            "{} × {} cells of {cell}, {} blank rows below each, on {}",
            cells.columns,
            cells.rows,
            self.text.leading().0,
            self.layout
        )
    }
}

/// The columns of `glyph`, each its lit pixels from the top.
fn glyph_columns(glyph: &GlyphBitmap) -> Vec<Vec<bool>> {
    let size = glyph.size();
    (0..size.width())
        .map(|column| (0..size.height()).map(|row| glyph.is_lit(column, row)).collect())
        .collect()
}

/// The terminal of `text` made with `nodes`, its cells' columns reached by
/// `lenses`.
fn build<N: Nodes>(text: &InterleavedText, nodes: &mut N, lenses: &[N::Node]) -> N::Node
where
    N::Node: Hash + Eq,
{
    let mut patches = HashMap::new();
    let font = build_with(text.text.glyphs(), nodes, |terms, glyph| {
        let patterns = patterns(terms, &mut patches, &glyph_columns(glyph));
        program(terms, patterns)
    });
    let mut terms = Terms::new(nodes);
    let layout = text.layout;
    let (cells, cell, line) = (text.cells(), text.cell(), text.line());
    let columns = list(&mut terms, lenses);
    let rows: Vec<N::Node> =
        (0..cells.rows).map(|row| row_handle(&mut terms, row * line, cell.height())).collect();
    let rows = list(&mut terms, &rows);
    let rods = Rods::new(&mut terms, layout, &every_rod(layout));
    let [starts, feeds] = rods.tables(&mut terms, layout);
    let shift = shift(&mut terms, layout.shape().rows, line);
    let blank = state(&mut terms, &rods, &Bits::off(layout), cell.width());
    let template = template(&mut terms, layout);
    record(&mut terms, &[columns, rows, starts, feeds, shift, blank, font, template])
}

/// A terminal on an interleaved display as a term,
/// `λs. s COLUMNS ROWS STARTS ZS SHIFT BLANK FONT TEMPLATE`:
///
/// * `COLUMNS`, the lenses of the cells' columns in the trie of a state,
///   which change a cell, in order;
/// * `ROWS`, the handles of the rows of text, in order: each takes a
///   column of bits apart down to the end of its glyphs' rows, hands them
///   to a patch and puts back what the patch gives;
/// * `STARTS` and `ZS`, the tables a column's runs are found with: for
///   every row, `λs. s LONG ENDS`, the long rod of the runs that start
///   there and their short rods by the row they end before; and the feeds
///   of the neutral rods, from `2Q` down, one pair fewer a run;
/// * `SHIFT`, which moves a column of bits up by a row of text;
/// * `BLANK`, the state with nothing written;
/// * the font, whose glyphs' programs are their columns' patches;
/// * `TEMPLATE`, the display with a hole for every rod of every column,
///   filled one rod at a time.
///
/// A state is `λs. s TRIE SHOWN`: the trie of the cells, each the list
/// of its columns, each column `λs. s BITS FEED`, its bits from the top
/// and its feed, `λacc k. acc r₁ (λacc. acc r₂ (… (λacc. k acc)))`, which
/// hands a template the rods of its runs and then neutral ones; and the
/// display it shows. The native value is the
/// [`InterleavedText`], shared; the term is made by
/// [`InterleavedText::term`] and not decoded.
pub struct InterleavedTerminal(());

impl TermType for InterleavedTerminal {
    type Value = Rc<InterleavedText>;

    fn signature() -> Signature {
        Signature::named("InterleavedTerminal")
    }
}
