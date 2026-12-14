//! Glyphs: the picture of a character, a grid of binary pixels, and the
//! term that stamps it into a display.

use std::fmt;

use lambda_term::{Importer, Node, TermId, TermStore};

use super::build::{Scope, Terms};
use crate::encoding::build::Nodes;
use crate::encoding::{DecodeError, Encoding, Found};
use crate::typed::{Signature, TermType, Typed};

/// The size of a glyph, and of the cell of a display that holds one: a
/// width and a height in pixels, neither of them zero.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct GlyphSize {
    width: u32,
    height: u32,
}

impl GlyphSize {
    /// The size `width` × `height`, or `None` if either is zero.
    #[must_use]
    pub const fn new(width: u32, height: u32) -> Option<Self> {
        if width == 0 || height == 0 { None } else { Some(Self { width, height }) }
    }

    /// The width in pixels.
    #[must_use]
    pub const fn width(self) -> u32 {
        self.width
    }

    /// The height in pixels.
    #[must_use]
    pub const fn height(self) -> u32 {
        self.height
    }

    /// The pixels of a glyph of the size.
    #[must_use]
    pub const fn pixels(self) -> u64 {
        self.width as u64 * self.height as u64
    }
}

impl fmt::Display for GlyphSize {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} × {}", self.width, self.height)
    }
}

/// The picture of a character: a grid of pixels, each lit or not, row by
/// row from the top.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct GlyphBitmap {
    size: GlyphSize,
    lit: Vec<bool>,
}

impl GlyphBitmap {
    /// A glyph of `size` with no pixel lit.
    #[must_use]
    pub fn blank(size: GlyphSize) -> Self {
        Self { size, lit: vec![false; size.pixels() as usize] }
    }

    /// A glyph of `size` with every pixel lit.
    #[must_use]
    pub fn full(size: GlyphSize) -> Self {
        Self { size, lit: vec![true; size.pixels() as usize] }
    }

    /// The outline of a glyph of `size`: its border lit, the rest not. It
    /// stands for a character that a font has no glyph for, if the font
    /// has no replacement character of its own.
    #[must_use]
    pub fn outline(size: GlyphSize) -> Self {
        let mut glyph = Self::blank(size);
        for row in 0..size.height {
            for column in 0..size.width {
                let border =
                    row == 0 || column == 0 || row + 1 == size.height || column + 1 == size.width;
                glyph.set(column, row, border);
            }
        }
        glyph
    }

    /// The glyph of `size` whose pixels are `lit`, row by row from the
    /// top, or `None` if there are not as many as the size has.
    #[must_use]
    pub fn new(size: GlyphSize, lit: Vec<bool>) -> Option<Self> {
        (lit.len() as u64 == size.pixels()).then_some(Self { size, lit })
    }

    /// The glyph drawn by `rows`, one string a row from the top, `#` for a
    /// lit pixel and anything else for one that is not, or `None` if the
    /// rows are not all as long or there are none.
    ///
    /// ```
    /// use lambda_library::components::display::text::GlyphBitmap;
    ///
    /// let tee = GlyphBitmap::drawn(&["###", ".#.", ".#."]).unwrap();
    /// assert_eq!((tee.size().width(), tee.size().height()), (3, 3));
    /// assert!(tee.is_lit(1, 2) && !tee.is_lit(0, 1));
    /// ```
    #[must_use]
    pub fn drawn(rows: &[&str]) -> Option<Self> {
        let width = rows.first()?.chars().count();
        let size = GlyphSize::new(u32::try_from(width).ok()?, u32::try_from(rows.len()).ok()?)?;
        let mut lit = Vec::with_capacity(size.pixels() as usize);
        for row in rows {
            if row.chars().count() != width {
                return None;
            }
            lit.extend(row.chars().map(|pixel| pixel == '#'));
        }
        Some(Self { size, lit })
    }

    /// The size.
    #[must_use]
    pub const fn size(&self) -> GlyphSize {
        self.size
    }

    /// Whether the pixel at `column` and `row` is lit.
    ///
    /// # Panics
    ///
    /// Panics if the pixel is outside the glyph.
    #[must_use]
    pub fn is_lit(&self, column: u32, row: u32) -> bool {
        self.lit[self.offset(column, row)]
    }

    /// Lights the pixel at `column` and `row`, or puts it out.
    ///
    /// # Panics
    ///
    /// Panics if the pixel is outside the glyph.
    pub fn set(&mut self, column: u32, row: u32, lit: bool) {
        let offset = self.offset(column, row);
        self.lit[offset] = lit;
    }

    /// The lit pixels, as their columns and rows, row by row from the top.
    pub fn lit(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        let width = self.size.width;
        (0..)
            .zip(&self.lit)
            .filter(|&(_, &lit)| lit)
            .map(move |(offset, _)| (offset % width, offset / width))
    }

    /// The number of lit pixels.
    #[must_use]
    pub fn lit_count(&self) -> usize {
        self.lit.iter().filter(|&&lit| lit).count()
    }

    fn offset(&self, column: u32, row: u32) -> usize {
        assert!(
            column < self.size.width && row < self.size.height,
            "the pixel {column}, {row} is outside a glyph of {}",
            self.size
        );
        (row as usize) * (self.size.width as usize) + column as usize
    }
}

impl fmt::Display for GlyphBitmap {
    /// The rows, `#` for a lit pixel and `.` for one that is not, each
    /// ended by a line break.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for row in 0..self.size.height {
            for column in 0..self.size.width {
                write!(formatter, "{}", if self.is_lit(column, row) { '#' } else { '.' })?;
            }
            writeln!(formatter)?;
        }
        Ok(())
    }
}

/// A glyph as a term: the program that stamps its lit pixels into the
/// trie of a display's rows, and leaves every other pixel as it was.
///
/// ```text
/// λset row column trie. row (λr₀ … r_{h−1}. column (λc₀ … c_{w−1}.
///     r_j (λcells. c_i set (… cells)) (… trie)))
/// ```
///
/// `row` and `column` are the lenses of a cell of a display, its `h` rows
/// and `w` columns as tuples (a [`CellRow`](super::CellRow) and a
/// [`CellColumn`](super::CellColumn)), and `set` is what a lit pixel's
/// cell becomes. Every row with a lit pixel is opened once, the topmost
/// first, and in it every lit pixel is set, the leftmost first. A row with
/// nothing lit is not opened, so a glyph costs its lit pixels and the rows
/// they are in. The native value is a [`GlyphBitmap`].
pub struct Glyph(());

impl TermType for Glyph {
    type Value = GlyphBitmap;

    fn signature() -> Signature {
        Signature::named("Glyph")
    }
}

/// The program of `glyph`, as [`Glyph`] describes.
pub(super) fn program<N: Nodes>(terms: &mut Terms<'_, N>, glyph: &GlyphBitmap) -> N::Node {
    let GlyphSize { width, height } = glyph.size;
    // set, row, column and trie, then the rows' lenses, then the columns'.
    let scope = Scope::new(4 + height + width);
    let (set, trie) = (0, 3);
    let row_lens = |row: u32| 4 + row;
    let column_lens = |column: u32| 4 + height + column;
    let mut rows: Vec<(u32, Vec<u32>)> = Vec::new();
    for (column, row) in glyph.lit() {
        match rows.last_mut() {
            Some((last, columns)) if *last == row => columns.push(column),
            _ => rows.push((row, vec![column])),
        }
    }
    let mut body = terms.var(&scope, trie);
    for (row, columns) in &rows {
        let inner = scope.under(1);
        let mut cells = terms.var(&inner, inner.last());
        for &column in columns {
            let lens = terms.var(&inner, column_lens(column));
            let set = terms.var(&inner, set);
            cells = terms.apply(lens, &[set, cells]);
        }
        let function = terms.lambdas(1, cells);
        let lens = terms.var(&scope, row_lens(*row));
        body = terms.apply(lens, &[function, body]);
    }
    let columns = terms.lambdas(width as usize, body);
    let column = terms.var(&Scope::new(4 + height), 2);
    let inner = terms.apply(column, &[columns]);
    let rows = terms.lambdas(height as usize, inner);
    let row = terms.var(&Scope::new(4), 1);
    let applied = terms.apply(row, &[rows]);
    terms.lambdas(4, applied)
}

/// Written as [`Glyph`] describes. Read back by its form, then built again
/// and compared: only the canonical program of a glyph decodes.
impl Encoding for Glyph {
    fn encode(glyph: &GlyphBitmap, store: &mut TermStore) -> Typed<Self> {
        let mut terms = Terms::new(store);
        Typed::assume(program(&mut terms, glyph))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<GlyphBitmap, DecodeError> {
        let error = |at: TermId| DecodeError::new(Self::signature(), Found::Body, at);
        let glyph = read_program(store, term).ok_or_else(|| error(term))?;
        let mut scratch = TermStore::new();
        let canonical = Self::encode(&glyph, &mut scratch).term();
        let copy = Importer::new().import(store, term, &mut scratch);
        if copy == canonical { Ok(glyph) } else { Err(error(term)) }
    }
}

/// `count` abstractions taken off `term`, and what they held.
fn strip(store: &TermStore, mut term: TermId, count: u32) -> Option<TermId> {
    for _ in 0..count {
        let Node::Abs(body) = store.node(term) else { return None };
        term = body;
    }
    Some(term)
}

/// The abstractions around `term` and what they hold.
fn strip_all(store: &TermStore, mut term: TermId) -> (u32, TermId) {
    let mut count = 0;
    while let Node::Abs(body) = store.node(term) {
        term = body;
        count += 1;
    }
    (count, term)
}

/// `function argument₁ … argumentₙ` taken apart, the arguments in order.
fn spine(store: &TermStore, mut term: TermId) -> (TermId, Vec<TermId>) {
    let mut arguments = Vec::new();
    while let Node::App(function, argument) = store.node(term) {
        arguments.push(argument);
        term = function;
    }
    arguments.reverse();
    (term, arguments)
}

/// The glyph a program of the form [`Glyph`] describes stamps, read off
/// its lenses; whether it is that form exactly is left to the comparison
/// with the canonical program.
fn read_program(store: &TermStore, term: TermId) -> Option<GlyphBitmap> {
    let body = strip(store, term, 4)?;
    let Node::App(_, rows) = store.node(body) else { return None };
    let (height, inner) = strip_all(store, rows);
    let Node::App(_, columns) = store.node(inner) else { return None };
    let (width, mut body) = strip_all(store, columns);
    let size = GlyphSize::new(width, height)?;
    let mut glyph = GlyphBitmap::blank(size);
    // Under set, row, column, trie, the rows' and the columns' lenses: a
    // row's lens is `width + height − 1 − row` binders up, a column's
    // `width − 1 − column`, one more inside a row's function.
    let depth = 4 + height + width;
    loop {
        let (head, arguments) = spine(store, body);
        match (store.node(head), arguments.as_slice()) {
            (Node::Var(index), []) if index.get() == depth - 1 - 3 => break,
            (Node::Var(index), [function, rest]) => {
                let row = (depth - 1).checked_sub(index.get())?.checked_sub(4)?;
                let mut cells = strip(store, *function, 1)?;
                loop {
                    let (head, arguments) = spine(store, cells);
                    match (store.node(head), arguments.as_slice()) {
                        (Node::Var(index), []) if index.get() == 0 => break,
                        (Node::Var(index), [_, inner]) => {
                            let column = depth.checked_sub(index.get())?.checked_sub(4 + height)?;
                            if column >= width || row >= height {
                                return None;
                            }
                            glyph.set(column, row, true);
                            cells = *inner;
                        }
                        _ => return None,
                    }
                }
                body = *rest;
            }
            _ => return None,
        }
    }
    Some(glyph)
}
