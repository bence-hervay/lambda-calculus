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
/// λset row column. row (λr₀ … r_{h−1}. column (λc₀ … c_{w−1}. WRITE))
/// ```
///
/// `row` and `column` are the lenses of a cell of a display, its `h` rows
/// and `w` columns as tuples (a [`CellRow`](super::CellRow) and a
/// [`CellColumn`](super::CellColumn)), `set` is the pixel a lit pixel
/// becomes, and `WRITE` is applied to the trie and a continuation `k`, to
/// which it hands the trie with the glyph stamped.
///
/// A write takes a trie and a continuation. The write of a lit pixel in
/// column `i` is `c_i set`, and of a row `j` with a lit pixel `r_j PIXELS`,
/// with `PIXELS` the writes of its lit pixels in turn, the leftmost first;
/// `WRITE` is the writes of the rows with a lit pixel in turn, the topmost
/// first, or `λx k. k x` if the glyph has none. Writes `w₁ … wₙ` in turn
/// are `w₁` alone if `n` is one, and otherwise each finished before the
/// next starts:
///
/// ```text
/// λx k. w₁ x (λy. w₂ y (λy. … (λy. wₙ y k)))
/// ```
///
/// A row with nothing lit is not opened, so a glyph costs its lit pixels
/// and the rows they are in. The native value is a [`GlyphBitmap`].
///
/// A [`Font`](super::Font) holds each glyph as a smaller program with this
/// normal form, which shares the sequencing among all the glyphs as three
/// closed terms.
pub struct Glyph(());

impl TermType for Glyph {
    type Value = GlyphBitmap;

    fn signature() -> Signature {
        Signature::named("Glyph")
    }
}

/// The closed terms a font's glyph programs are made of, made once and
/// shared by every program made with them.
///
/// ```text
/// THEN = λf g set x k. f set x (λy. g set y k)
/// LINE = λr p set. r (p set)
/// SKIP = λset x k. k x
/// ```
///
/// Here a write is given `set` first: a column's lens `c_i` is the write
/// of its pixel, `LINE r_j p` the write of a row whose pixels `p` writes,
/// and `THEN f g` writes `f` and then `g`. A glyph's program is
///
/// ```text
/// λset row column. row (λr₀ … r_{h−1}. column (λc₀ … c_{w−1}.
///     THEN (LINE r_j (THEN c_i (… c_i′))) (… (LINE r_j′ …)) set))
/// ```
///
/// or `SKIP set` in place of the writes when nothing is lit, and its
/// normal form is the [`Glyph`]: so besides its binders a program takes at
/// most three nodes a lit pixel and five a row with one, where its normal
/// form takes a binder and more for each.
pub(super) struct Writes<Node> {
    /// `λf g set x k. f set x (λy. g set y k)`.
    then: Node,
    /// `λr p set. r (p set)`.
    line: Node,
    /// `λset x k. k x`.
    skip: Node,
}

impl<Node: Copy> Writes<Node> {
    /// The terms, made with `terms`.
    pub(super) fn new<N: Nodes<Node = Node>>(terms: &mut Terms<'_, N>) -> Self {
        // THEN: f, g, set, x and k, then y.
        let (f, g, set, x, k, y) = (0, 1, 2, 3, 4, 5);
        let scope = Scope::new(5);
        let inside = scope.under(1);
        let after = [terms.var(&inside, set), terms.var(&inside, y), terms.var(&inside, k)];
        let second = terms.var(&inside, g);
        let after = terms.apply(second, &after);
        let after = terms.lambdas(1, after);
        let first = terms.var(&scope, f);
        let arguments = [terms.var(&scope, set), terms.var(&scope, x), after];
        let body = terms.apply(first, &arguments);
        let then = terms.lambdas(5, body);
        // LINE: r, p and set.
        let scope = Scope::new(3);
        let (r, p, set) = (0, 1, 2);
        let pixels = terms.var(&scope, p);
        let set = terms.var(&scope, set);
        let pixels = terms.apply(pixels, &[set]);
        let lens = terms.var(&scope, r);
        let body = terms.apply(lens, &[pixels]);
        let line = terms.lambdas(3, body);
        // SKIP: set, x and k.
        let scope = Scope::new(3);
        let (x, k) = (1, 2);
        let handed = terms.var(&scope, k);
        let given = terms.var(&scope, x);
        let body = terms.apply(handed, &[given]);
        let skip = terms.lambdas(3, body);
        Self { then, line, skip }
    }

    /// `write`, and then `rest` if there is more to write.
    fn then<N: Nodes<Node = Node>>(
        &self,
        terms: &mut Terms<'_, N>,
        write: Node,
        rest: Option<Node>,
    ) -> Node {
        match rest {
            None => write,
            Some(rest) => terms.apply(self.then, &[write, rest]),
        }
    }
}

/// The program of `glyph` made of `writes`, as [`Writes`] describes: a
/// term whose normal form is the [`Glyph`].
pub(super) fn program<N: Nodes>(
    terms: &mut Terms<'_, N>,
    writes: &Writes<N::Node>,
    glyph: &GlyphBitmap,
) -> N::Node {
    let GlyphSize { width, height } = glyph.size;
    // set, row and column, then the rows' lenses, then the columns'.
    let scope = Scope::new(3 + height + width);
    let row_lens = |row: u32| 3 + row;
    let column_lens = |column: u32| 3 + height + column;
    // Each sequence is made from its last write backwards.
    let mut lines = None;
    for (row, columns) in lit_rows(glyph).iter().rev() {
        let mut pixels = None;
        for &column in columns.iter().rev() {
            let lens = terms.var(&scope, column_lens(column));
            pixels = Some(writes.then(terms, lens, pixels));
        }
        let pixels = pixels.expect("a row with a lit pixel");
        let lens = terms.var(&scope, row_lens(*row));
        let line = terms.apply(writes.line, &[lens, pixels]);
        lines = Some(writes.then(terms, line, lines));
    }
    let write = lines.unwrap_or(writes.skip);
    let set = terms.var(&scope, 0);
    let body = terms.apply(write, &[set]);
    let columns = terms.lambdas(width as usize, body);
    let column = terms.var(&Scope::new(3 + height), 2);
    let inner = terms.apply(column, &[columns]);
    let rows = terms.lambdas(height as usize, inner);
    let row = terms.var(&Scope::new(3), 1);
    let applied = terms.apply(row, &[rows]);
    terms.lambdas(3, applied)
}

/// The rows with a lit pixel of `glyph`, the topmost first, each with the
/// columns of its lit pixels, the leftmost first.
fn lit_rows(glyph: &GlyphBitmap) -> Vec<(u32, Vec<u32>)> {
    let mut rows: Vec<(u32, Vec<u32>)> = Vec::new();
    for (column, row) in glyph.lit() {
        match rows.last_mut() {
            Some((last, columns)) if *last == row => columns.push(column),
            _ => rows.push((row, vec![column])),
        }
    }
    rows
}

/// The writes that `write` makes of `items` at `scope`, in turn, as
/// [`Glyph`] describes: the only one alone, or each finished before the
/// next starts.
fn in_turn<N: Nodes, T>(
    terms: &mut Terms<'_, N>,
    scope: Scope,
    items: &[T],
    mut write: impl FnMut(&mut Terms<'_, N>, Scope, &T) -> N::Node,
) -> N::Node {
    if let [only] = items {
        return write(terms, scope, only);
    }
    // λx k. w₁ x (λy. w₂ y (… (λy. wₙ y k))), made from the last write
    // outwards: the write at `place` is under `place` of the y.
    let inside = scope.under(2);
    let (given, handed) = (inside.last() - 1, inside.last());
    let mut body = None;
    for (place, item) in items.iter().enumerate().rev() {
        let here = inside.under(place as u32);
        let continuation = match body.take() {
            None => terms.var(&here, handed),
            Some(rest) => terms.lambdas(1, rest),
        };
        let trie = terms.var(&here, if place == 0 { given } else { here.last() });
        let write = write(terms, here, item);
        body = Some(terms.apply(write, &[trie, continuation]));
    }
    let body = body.expect("writes in turn are at least two");
    terms.lambdas(2, body)
}

/// The [`Glyph`] of `glyph`, its normal form.
fn normal_form<N: Nodes>(terms: &mut Terms<'_, N>, glyph: &GlyphBitmap) -> N::Node {
    let GlyphSize { width, height } = glyph.size;
    // set, row and column, then the rows' lenses, then the columns'.
    let scope = Scope::new(3 + height + width);
    let rows = lit_rows(glyph);
    let write = if rows.is_empty() {
        // λx k. k x
        let inside = scope.under(2);
        let handed = terms.var(&inside, inside.last());
        let given = terms.var(&inside, inside.last() - 1);
        let body = terms.apply(handed, &[given]);
        terms.lambdas(2, body)
    } else {
        in_turn(terms, scope, &rows, |terms, here, (row, columns)| {
            let pixels = in_turn(terms, here, columns, |terms, here, &column| {
                let lens = terms.var(&here, 3 + height + column);
                let set = terms.var(&here, 0);
                terms.apply(lens, &[set])
            });
            let lens = terms.var(&here, 3 + row);
            terms.apply(lens, &[pixels])
        })
    };
    let columns = terms.lambdas(width as usize, write);
    let column = terms.var(&Scope::new(3 + height), 2);
    let inner = terms.apply(column, &[columns]);
    let rows = terms.lambdas(height as usize, inner);
    let row = terms.var(&Scope::new(3), 1);
    let applied = terms.apply(row, &[rows]);
    terms.lambdas(3, applied)
}

/// Written as [`Glyph`] describes. Read back by its form, then built again
/// and compared: only the canonical normal form of a glyph decodes.
impl Encoding for Glyph {
    fn encode(glyph: &GlyphBitmap, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(normal_form(&mut Terms::new(store), glyph))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<GlyphBitmap, DecodeError> {
        let error = |at: TermId| DecodeError::new(Self::signature(), Found::Body, at);
        let glyph = read_glyph(store, term).ok_or_else(|| error(term))?;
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

/// A write of writes in turn: the lens it starts with, the one argument
/// the lens is given before the trie, and the binders around it.
type Write = (TermId, TermId, u32);

/// The writes in turn that `term`, `depth` binders in, makes, if it has
/// the form of [`Glyph`]'s writes in turn.
fn read_in_turn(store: &TermStore, term: TermId, depth: u32) -> Option<Vec<Write>> {
    let Node::Abs(_) = store.node(term) else {
        let Node::App(lens, argument) = store.node(term) else { return None };
        return Some(vec![(lens, argument, depth)]);
    };
    let (mut term, mut depth) = (strip(store, term, 2)?, depth + 2);
    let mut writes = Vec::new();
    loop {
        let (lens, arguments) = spine(store, term);
        let [argument, _, continuation] = arguments[..] else { return None };
        writes.push((lens, argument, depth));
        match store.node(continuation) {
            Node::Abs(inner) => (term, depth) = (inner, depth + 1),
            _ => return Some(writes),
        }
    }
}

/// The glyph a term of the form [`Glyph`] describes stamps, read off its
/// lenses; whether it is that form exactly is left to the comparison with
/// the canonical term.
fn read_glyph(store: &TermStore, term: TermId) -> Option<GlyphBitmap> {
    let body = strip(store, term, 3)?;
    let Node::App(_, rows) = store.node(body) else { return None };
    let (height, inner) = strip_all(store, rows);
    let Node::App(_, columns) = store.node(inner) else { return None };
    // The columns' binders, and those of the writes in turn unless there
    // is one write alone, which is a lens applied to more than a variable.
    let (binders, body) = strip_all(store, columns);
    let alone = matches!(spine(store, body).1[..],
        [argument] if !matches!(store.node(argument), Node::Var(_)));
    let width = if alone { binders } else { binders.checked_sub(2)? };
    let write = strip(store, columns, width)?;
    let size = GlyphSize::new(width, height)?;
    let mut glyph = GlyphBitmap::blank(size);
    // The binders are set, row, column, the rows' lenses, the columns'
    // lenses and those of the writes: a lens is found by its position from
    // the outermost, the first of `count` from `first`.
    let lens = |term: TermId, depth: u32, first: u32, count: u32| {
        let Node::Var(index) = store.node(term) else { return None };
        let place = (depth - 1).checked_sub(index.get())?.checked_sub(first)?;
        (place < count).then_some(place)
    };
    // With nothing lit, `λx k. k x` is no write in turn and reads as none.
    let depth = 3 + height + width;
    for (row, pixels, depth) in read_in_turn(store, write, depth).unwrap_or_default() {
        let row = lens(row, depth, 3, height)?;
        for (column, _, depth) in read_in_turn(store, pixels, depth)? {
            glyph.set(lens(column, depth, 3 + height, width)?, row, true);
        }
    }
    Some(glyph)
}
