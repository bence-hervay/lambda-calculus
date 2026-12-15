//! A page of text on an interleaved display: what it shows, where it
//! writes next, the bytes of a character not yet finished, and its term.

use lambda_term::{Importer, Index, Node, TermId, TermStore};

use super::super::grid::{self, Canvas, Path, Row, Shape};
use super::super::text::build::Terms;
use super::super::text::page::PageState;
use super::super::text::{Cursor, GlyphSize, Leading, OtherTerminal};
use super::bits::Bits;
use super::layout::{Cycles, Layout};
use super::pieces::{Rods, list, record, rods_of, row_handle, state};
use super::terminal::InterleavedText;
use crate::encoding::{DecodeError, Encoding, Found};
use crate::reference::{Sampled, Specified};
use crate::typed::{Boolean, Byte, List, Signature, TermType, Typed};

/// A page of text on an interleaved display: the text page it is, kept as
/// a text display keeps one, and the cycles of its display's pixels.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct InterleavedPageState {
    page: PageState,
    cycles: Cycles,
}

impl InterleavedPageState {
    /// The page of `text` with nothing written.
    #[must_use]
    pub fn empty(text: &InterleavedText) -> Self {
        Self { page: PageState::empty(text.text()), cycles: text.layout().cycles() }
    }

    /// The page after `bytes` are written, as
    /// [`PageState::appended`] writes them: the meaning of
    /// `display_interleaved_append`.
    ///
    /// # Errors
    ///
    /// Fails if the page is not of the terminal.
    pub fn appended(&self, text: &InterleavedText, bytes: &[u8]) -> Result<Self, OtherTerminal> {
        if self.cycles != text.layout().cycles() {
            return Err(OtherTerminal);
        }
        let page = self.page.appended(text.text(), bytes)?;
        Ok(Self { page, cycles: self.cycles })
    }

    /// The text page: its cells, cursor and pending bytes, and its pixels.
    #[must_use]
    pub const fn page(&self) -> &PageState {
        &self.page
    }

    /// The layout of the display.
    ///
    /// # Panics
    ///
    /// Panics if the page is not of an [`InterleavedText`]: none is made
    /// otherwise.
    #[must_use]
    pub fn layout(&self) -> Layout {
        Layout::new(self.page.canvas().shape(), self.cycles).expect("the page of a display")
    }

    /// What the display shows: a pixel on where the page has written one.
    #[must_use]
    pub fn bits(&self) -> Bits {
        let on = InterleavedText::BINARY.on();
        let lit = self.page.canvas().shades().iter().map(|&shade| shade == on).collect();
        Bits::new(self.layout(), lit).expect("a bit for every pixel")
    }

    /// The pixel rows of a row of text.
    const fn line(&self) -> u32 {
        self.page.cell().height() + self.page.leading().0
    }
}

/// A page of text on an interleaved display as a term,
/// `λs. s STATE LINE LEFT ROW BELOW PENDING`, a text page whose display is
/// the state of an [`InterleavedTerminal`](super::InterleavedTerminal):
///
/// * `STATE`, `λs. s TRIE SHOWN`, the trie of the cells' columns and the
///   [display](super::Interleaved) it shows;
/// * `LINE` and `LEFT`, the lenses of every cell's columns and of those
///   from the cursor on;
/// * `ROW` and `BELOW`, the handles of the cursor's row of text and of the
///   rows below it;
/// * `PENDING`, the [`List`] of the [`Byte`]s of an unfinished character.
///
/// The native value is an [`InterleavedPageState`].
pub struct InterleavedPage(());

impl InterleavedPage {
    /// The display of the page `page`, its state's second field, as it
    /// stands.
    ///
    /// # Errors
    ///
    /// Fails, saying where, if `page` is not a selector applied to the six
    /// fields of a page and its state a selector applied to two.
    pub fn display(store: &TermStore, page: TermId) -> Result<TermId, DecodeError> {
        let [state, ..] = fields::<6>(store, page)?;
        fields::<2>(store, state).map(|[_, shown]| shown)
    }
}

impl TermType for InterleavedPage {
    type Value = InterleavedPageState;

    fn signature() -> Signature {
        Signature::named("InterleavedPage")
    }
}

/// The `COUNT` fields of a record `λs. s f₁ … f_COUNT`.
fn fields<const COUNT: usize>(
    store: &TermStore,
    term: TermId,
) -> Result<[TermId; COUNT], DecodeError> {
    let error = |found| DecodeError::new(InterleavedPage::signature(), found, term);
    let Node::Abs(mut body) = store.node(term) else {
        return Err(error(Found::Binders { expected: 1, found: 0 }));
    };
    let mut fields = Vec::new();
    while let Node::App(function, argument) = store.node(body) {
        fields.push(argument);
        body = function;
    }
    fields.reverse();
    if store.node(body) != Node::Var(Index::ZERO) {
        return Err(error(Found::Body));
    }
    fields.try_into().map_err(|_| error(Found::Body))
}

/// The elements of a Scott list, `λn c. c h t` down to `λn c. n`.
fn elements(store: &TermStore, mut term: TermId) -> Option<Vec<TermId>> {
    let mut elements = Vec::new();
    loop {
        let Node::Abs(inner) = store.node(term) else { return None };
        let Node::Abs(body) = store.node(inner) else { return None };
        match store.node(body) {
            Node::Var(index) if index == Index::new(1) => return Some(elements),
            Node::App(applied, tail) => {
                let Node::App(selector, head) = store.node(applied) else { return None };
                if store.node(selector) != Node::Var(Index::ZERO) {
                    return None;
                }
                elements.push(head);
                term = tail;
            }
            _ => return None,
        }
    }
}

/// The binders of a term, how high a rod is.
fn binders(store: &TermStore, mut term: TermId) -> u32 {
    let mut count = 0;
    while let Node::Abs(body) = store.node(term) {
        count += 1;
        term = body;
    }
    count
}

/// The first rod a feed `λacc k. acc r … ` hands on.
fn first_rod(store: &TermStore, feed: TermId) -> Option<TermId> {
    let Node::Abs(inner) = store.node(feed) else { return None };
    let Node::Abs(body) = store.node(inner) else { return None };
    let Node::App(applied, _) = store.node(body) else { return None };
    let Node::App(_, rod) = store.node(applied) else { return None };
    Some(rod)
}

/// The pixel rows a row's handle skips and the rows it hands on, read from
/// its form: `λf bits k.`, then a list taken apart, `l (λz. z) (λb t. …)`,
/// for every row down to the end of the glyphs', then `f` applied to the
/// glyphs' rows and a continuation.
fn row_span(store: &TermStore, handle: TermId) -> Option<(u32, u32)> {
    let mut body = handle;
    for _ in 0..3 {
        let Node::Abs(inner) = store.node(body) else { return None };
        body = inner;
    }
    let identity = |term: TermId| matches!(store.node(term), Node::Abs(inner) if store.node(inner) == Node::Var(Index::ZERO));
    let mut taken = 0_u32;
    loop {
        if let Node::App(applied, taken_apart) = store.node(body)
            && let Node::App(list, bottom) = store.node(applied)
            && matches!(store.node(list), Node::Var(_))
            && identity(bottom)
            && let Node::Abs(inner) = store.node(taken_apart)
            && let Node::Abs(rest) = store.node(inner)
        {
            taken += 1;
            body = rest;
            continue;
        }
        let mut arguments = 0_u32;
        let mut head = body;
        while let Node::App(function, _) = store.node(head) {
            arguments += 1;
            head = function;
        }
        let height = arguments.checked_sub(1)?;
        return Some((taken.checked_sub(height)?, height));
    }
}

/// The cycles of a display of `shape` whose long rods are `height` high,
/// if a display of `shape` has rods that high.
fn cycles_of(shape: Shape, height: u32) -> Option<Cycles> {
    let side = 8 * u64::from(shape.rows.div_ceil(2)) + 4;
    let rows = u64::from(shape.rows);
    (1..=2_u64).find_map(|sigma| {
        let twice = 2 * u64::from(height).checked_sub(sigma)?;
        if twice == 0 || twice % (rows * side) != 0 {
            return None;
        }
        let cycles = Cycles::new(u32::try_from(twice / (rows * side)).ok()?).ok()?;
        let layout = Layout::new(shape, cycles).ok()?;
        (layout.rod_height().0 == height).then_some(cycles)
    })
}

/// Pages of three cells by two in the font of the text checks, of one
/// cycle and two: empty, part of a row written, a character pending and
/// the last row reached.
impl Sampled for InterleavedPage {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let mut samples = Vec::new();
        for cycles in [1, 2] {
            let text = super::checks::text(3, 2, Leading(1), cycles);
            let empty = InterleavedPageState::empty(&text);
            for before in [&b""[..], b"ab", &[b'a', 0xE2], b"a\nbb"] {
                if let Ok(page) = empty.appended(&text, before) {
                    samples.push(Specified::value(page, store));
                }
            }
        }
        samples
    }
}

/// Written as [`InterleavedPage`] describes, each rod and column made
/// once. Read back by its form, then built again and compared: only the
/// canonical term of a page decodes.
impl Encoding for InterleavedPage {
    fn encode(page: &InterleavedPageState, store: &mut TermStore) -> Typed<Self> {
        let text = &page.page;
        let (cells, cell, cursor, line) = (text.cells(), text.cell(), text.cursor(), page.line());
        let bits = page.bits();
        let layout = bits.layout();
        let lenses: Vec<TermId> = (0..cells.columns)
            .map(|column| {
                let path = Path::to(column, cells.columns).expect("a column of the cells");
                Row::encode(&path, store).term()
            })
            .collect();
        let pending = <List<Byte>>::encode(&text.pending().to_vec(), store).term();
        let mut terms = Terms::new(store);
        let rods = Rods::new(&mut terms, layout, &rods_of(&bits));
        let state = state(&mut terms, &rods, &bits, cell.width());
        let line_lenses = list(&mut terms, &lenses);
        let left = list(&mut terms, &lenses[cursor.column as usize..]);
        let row = row_handle(&mut terms, cursor.row * line, cell.height());
        let below: Vec<TermId> = (cursor.row + 1..cells.rows)
            .map(|row| row_handle(&mut terms, row * line, cell.height()))
            .collect();
        let below = list(&mut terms, &below);
        Typed::assume(record(&mut terms, &[state, line_lenses, left, row, below, pending]))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<InterleavedPageState, DecodeError> {
        let error = |at: TermId| DecodeError::new(Self::signature(), Found::Body, at);
        let [state, line_lenses, left, row, below, pending] = fields::<6>(store, term)?;
        let [trie, _] = fields::<2>(store, state)?;
        let cells = grid::trie_cells(store, trie).ok_or_else(|| error(trie))?;
        let deepest = grid::trie::height(cells.len());
        let mut columns: Vec<Vec<bool>> = Vec::new();
        let mut width = None;
        let mut long = None;
        for (level, wrapped) in cells {
            let cell =
                grid::unwrap(store, wrapped, deepest - level).ok_or_else(|| error(wrapped))?;
            let records = elements(store, cell).ok_or_else(|| error(cell))?;
            if records.is_empty() || *width.get_or_insert(records.len()) != records.len() {
                return Err(error(cell));
            }
            for record in records {
                let [values, feed] = fields::<2>(store, record)?;
                columns.push(<List<Boolean>>::decode(store, values)?);
                let rod = first_rod(store, feed).ok_or_else(|| error(feed))?;
                long.get_or_insert(binders(store, rod));
            }
        }
        let count = |items: usize| u32::try_from(items).map_err(|_| error(term));
        let width = count(width.ok_or_else(|| error(trie))?)?;
        let rows = count(columns.first().map(Vec::len).ok_or_else(|| error(trie))?)?;
        if columns.iter().any(|column| column.len() != rows as usize) {
            return Err(error(trie));
        }
        let shape = Shape { columns: count(columns.len())?, rows };
        let cycles = long.and_then(|long| cycles_of(shape, long)).ok_or_else(|| error(state))?;
        let line_count =
            count(elements(store, line_lenses).ok_or_else(|| error(line_lenses))?.len())?;
        let left_lenses = elements(store, left).ok_or_else(|| error(left))?;
        let (skip, height) = row_span(store, row).ok_or_else(|| error(row))?;
        let rows_left = count(elements(store, below).ok_or_else(|| error(below))?.len())? + 1;
        let pending = <List<Byte>>::decode(store, pending)?;
        let line = rows.checked_sub(skip).ok_or_else(|| error(row))? / rows_left;
        let leading = Leading(line.checked_sub(height).ok_or_else(|| error(row))?);
        let cell = GlyphSize::new(width, height).ok_or_else(|| error(row))?;
        let text_cells = Shape { columns: line_count, rows: rows / line.max(1) };
        let cursor = Cursor {
            column: text_cells
                .columns
                .checked_sub(count(left_lenses.len())?)
                .ok_or_else(|| error(left))?,
            row: text_cells.rows.checked_sub(rows_left).ok_or_else(|| error(below))?,
        };
        if text_cells.columns.checked_mul(width) != Some(shape.columns)
            || text_cells.rows.checked_mul(line) != Some(rows)
        {
            return Err(error(term));
        }
        let binary = InterleavedText::BINARY;
        let shades = (0..rows as usize)
            .flat_map(|row| columns.iter().map(move |column| binary.shade(column[row])))
            .collect();
        let canvas = Canvas::new(shape, shades).map_err(|_| error(term))?;
        let page = PageState::from_parts(text_cells, cell, leading, canvas, cursor, pending);
        let page = InterleavedPageState { page, cycles };
        let mut scratch = TermStore::new();
        let canonical = Self::encode(&page, &mut scratch).term();
        let copy = Importer::new().import(store, term, &mut scratch);
        if copy == canonical { Ok(page) } else { Err(error(term)) }
    }
}
