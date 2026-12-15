//! A page: what a terminal shows, where it writes next, and the bytes of a
//! character it has not finished reading.

use std::fmt;

use lambda_term::{Importer, Index, Node, TermId, TermStore};

use super::checks;
use super::glyph::{GlyphBitmap, GlyphSize};
use super::terminal::{
    CellColumn, CellRow, Leading, TextLayout, column_paths, geometry, row_paths,
};
use crate::components::display::grid::{Canvas, Display, Path, Position, Shape};
use crate::components::display::pixel::Shade;
use crate::encoding::{DecodeError, Encoding, Found};
use crate::reference::{Sampled, Specified};
use crate::typed::{Byte, List, Signature, TermType, Typed};

/// Where a page writes its next character: a column and a row of cells,
/// both counted from zero. The column is the number of columns when the
/// row is full; the next character then goes to the start of the next row.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Cursor {
    /// The column of cells.
    pub column: u32,
    /// The row of cells.
    pub row: u32,
}

/// What a terminal shows and how it goes on: the display, the cursor and
/// the bytes of a character that the text so far ends inside.
///
/// Text is appended a piece at a time ([`appended`](Self::appended)), as a
/// model writes it, a token's bytes after another; a token can end inside
/// a character, and the next one finishes it, so the bytes of an
/// unfinished character wait in the page until the rest comes. A line
/// break starts the next row, a character past the last column too, and
/// past the last row the display scrolls up by a row: it shows the last
/// rows of the text, and stays the same size however long the text is.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PageState {
    cells: Shape,
    cell: GlyphSize,
    leading: Leading,
    canvas: Canvas,
    cursor: Cursor,
    pending: Vec<u8>,
}

/// A page that is not of its terminal: other cells, another cell size, or
/// another size of pixels.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OtherTerminal;

impl fmt::Display for OtherTerminal {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "the page is not of the terminal's shape, cell or pixels")
    }
}

impl std::error::Error for OtherTerminal {}

impl PageState {
    /// The page of `layout` with nothing written: the display blank, the
    /// cursor at the first cell, nothing pending.
    #[must_use]
    pub fn empty(layout: &TextLayout) -> Self {
        Self {
            cells: layout.cells(),
            cell: layout.cell(),
            leading: layout.leading(),
            canvas: layout.blank(),
            cursor: Cursor { column: 0, row: 0 },
            pending: Vec::new(),
        }
    }

    /// The page of `cells` of `cell` with `leading`, showing `canvas`, the
    /// cursor at `cursor` and `pending` waiting: for a display that keeps
    /// the same page in another form, which checks that the parts agree.
    pub(crate) const fn from_parts(
        cells: Shape,
        cell: GlyphSize,
        leading: Leading,
        canvas: Canvas,
        cursor: Cursor,
        pending: Vec<u8>,
    ) -> Self {
        Self { cells, cell, leading, canvas, cursor, pending }
    }

    /// The display.
    #[must_use]
    pub const fn canvas(&self) -> &Canvas {
        &self.canvas
    }

    /// Where the next character goes.
    #[must_use]
    pub const fn cursor(&self) -> Cursor {
        self.cursor
    }

    /// The bytes of a character that has not ended yet.
    #[must_use]
    pub fn pending(&self) -> &[u8] {
        &self.pending
    }

    /// The cells.
    #[must_use]
    pub const fn cells(&self) -> Shape {
        self.cells
    }

    /// The size of a cell's glyph.
    #[must_use]
    pub const fn cell(&self) -> GlyphSize {
        self.cell
    }

    /// The blank rows below every row of text.
    #[must_use]
    pub const fn leading(&self) -> Leading {
        self.leading
    }

    /// The pixel rows of a row of text, its glyphs' and its leading.
    const fn line(&self) -> u32 {
        self.cell.height() + self.leading.0
    }

    /// The page after `bytes` are written in `layout`: the meaning of
    /// `display_text_append`.
    ///
    /// The bytes go after the pending ones and are read as
    /// [`String::from_utf8_lossy`] reads them, every part that is no UTF-8
    /// one replacement, except that a character the bytes end inside of
    /// is kept pending. A line break moves to the start of the next row,
    /// every other character is drawn in the font, or the replacement if
    /// the font has no glyph, at the cursor, which then moves right; a
    /// character that finds the row full goes to the start of the next
    /// row. When there is no next row, every row moves up by one, the top
    /// one is lost and the bottom one is blank.
    ///
    /// ```
    /// use std::rc::Rc;
    /// use lambda_library::components::display::grid::Shape;
    /// use lambda_library::components::display::pixel::{Binary, PixelSize};
    /// use lambda_library::components::display::text::{
    ///     GlyphBitmap, GlyphSet, Leading, PageState, TextLayout,
    /// };
    ///
    /// let dot = GlyphBitmap::drawn(&["#"]).unwrap();
    /// let glyphs = GlyphSet::new(dot.size(), [('.', dot)])?;
    /// let layout = TextLayout::new(
    ///     Rc::new(glyphs),
    ///     Shape { columns: 2, rows: 2 },
    ///     Leading(1),
    ///     Binary::new(PixelSize::new(2)?),
    /// )?;
    /// let empty = PageState::empty(&layout);
    /// let whole = empty.appended(&layout, "..\n.é".as_bytes())?;
    /// let halves = empty.appended(&layout, b"..\n.\xC3")?;
    /// assert_eq!(halves.pending(), b"\xC3");
    /// assert_eq!(halves.appended(&layout, b"\xA9")?, whole);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Fails if the page is not of the layout.
    pub fn appended(&self, layout: &TextLayout, bytes: &[u8]) -> Result<Self, OtherTerminal> {
        self.check(layout)?;
        let mut page = self.clone();
        let mut data = std::mem::take(&mut page.pending);
        data.extend_from_slice(bytes);
        let mut rest = data.as_slice();
        loop {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    text.chars().for_each(|character| page.write(layout, character));
                    break;
                }
                Err(error) => {
                    let (valid, after) = rest.split_at(error.valid_up_to());
                    let text = std::str::from_utf8(valid).expect("valid up to here");
                    text.chars().for_each(|character| page.write(layout, character));
                    if let Some(length) = error.error_len() {
                        page.write(layout, char::REPLACEMENT_CHARACTER);
                        rest = &after[length..];
                    } else {
                        page.pending = after.to_vec();
                        break;
                    }
                }
            }
        }
        Ok(page)
    }

    fn check(&self, layout: &TextLayout) -> Result<(), OtherTerminal> {
        let same = self.cells == layout.cells()
            && self.cell == layout.cell()
            && self.leading == layout.leading()
            && self.canvas.size() == layout.binary().size();
        if same { Ok(()) } else { Err(OtherTerminal) }
    }

    fn write(&mut self, layout: &TextLayout, character: char) {
        if character == '\n' {
            self.next_row(layout);
            return;
        }
        if self.cursor.column == self.cells.columns {
            self.next_row(layout);
        }
        let glyph = layout.glyphs().drawn(character);
        let (left, top) = (self.cursor.column * self.cell.width(), self.cursor.row * self.line());
        let on = layout.binary().on();
        for (column, row) in glyph.lit() {
            self.canvas
                .set(Position { column: left + column, row: top + row }, on)
                .expect("a cell is on the display");
        }
        self.cursor.column += 1;
    }

    fn next_row(&mut self, layout: &TextLayout) {
        self.cursor.column = 0;
        if self.cursor.row + 1 < self.cells.rows {
            self.cursor.row += 1;
            return;
        }
        let shape = self.canvas.shape();
        let shift = self.line();
        let off = layout.binary().off();
        for row in 0..shape.rows {
            for column in 0..shape.columns {
                let below = Position { column, row: row + shift };
                let shade = if row + shift < shape.rows { self.canvas.shade(below) } else { off };
                self.canvas.set(Position { column, row }, shade).expect("a pixel of the display");
            }
        }
    }
}

/// `canvas` with the cell whose pixel columns and rows `columns` and `rows`
/// lead to cleared and `glyph` stamped there, or `None` if the paths lead
/// to no pixel of it or are not as many as the glyph is wide and high: the
/// meaning of `display_text_put`.
#[must_use]
pub fn put(
    mut canvas: Canvas,
    columns: &[Path],
    rows: &[Path],
    glyph: Option<&GlyphBitmap>,
    on: Shade,
    off: Shade,
) -> Option<Canvas> {
    let shape = canvas.shape();
    let columns: Vec<u32> =
        columns.iter().map(|path| path.index_in(shape.columns)).collect::<Option<_>>()?;
    let rows: Vec<u32> =
        rows.iter().map(|path| path.index_in(shape.rows)).collect::<Option<_>>()?;
    for &row in &rows {
        for &column in &columns {
            canvas.set(Position { column, row }, off).ok()?;
        }
    }
    if let Some(glyph) = glyph {
        let size = glyph.size();
        if columns.len() != size.width() as usize || rows.len() != size.height() as usize {
            return None;
        }
        for (column, row) in glyph.lit() {
            let position = Position { column: columns[column as usize], row: rows[row as usize] };
            canvas.set(position, on).ok()?;
        }
    }
    Some(canvas)
}

/// A page as a term, `λs. s DISPLAY LINE LEFT ROW BELOW PENDING`:
///
/// * `DISPLAY`, the [`Display`];
/// * `LINE`, the [`List`] of every [`CellColumn`] of a row, and `LEFT` the
///   ones from the cursor's on, empty when the row is full;
/// * `ROW`, the cursor's [`CellRow`], and `BELOW` the list of the rows
///   below it;
/// * `PENDING`, the [`List`] of the [`Byte`]s of an unfinished character.
///
/// The cursor is held as the lenses still to come, so that moving on is
/// taking the head of a list, whatever the column. The native value is a
/// [`PageState`].
pub struct Page(());

impl Page {
    /// The display of the page `page`, its first field, as it stands: not
    /// read, so that a page of any terminal, or one whose display is in the
    /// middle of a write, gives it.
    ///
    /// # Errors
    ///
    /// Fails, saying where, if `page` is not a selector applied to the six
    /// fields of a page.
    pub fn display(store: &TermStore, page: TermId) -> Result<TermId, DecodeError> {
        fields(store, page).map(|fields| fields[0])
    }
}

/// The six fields of a page's term, display first.
fn fields(store: &TermStore, term: TermId) -> Result<[TermId; 6], DecodeError> {
    let Node::Abs(mut body) = store.node(term) else {
        return Err(DecodeError::new(
            Page::signature(),
            Found::Binders { expected: 1, found: 0 },
            term,
        ));
    };
    let mut fields = Vec::new();
    while let Node::App(function, argument) = store.node(body) {
        fields.push(argument);
        body = function;
    }
    fields.reverse();
    if store.node(body) != Node::Var(Index::ZERO) {
        return Err(DecodeError::new(Page::signature(), Found::Body, term));
    }
    fields.try_into().map_err(|_| DecodeError::new(Page::signature(), Found::Body, term))
}

impl TermType for Page {
    type Value = PageState;

    fn signature() -> Signature {
        Signature::named("Page")
    }
}

/// Pages of a terminal of three cells by two in the font of the checks:
/// empty, part of a row written, a character pending and the last row
/// reached.
impl Sampled for Page {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let layout = checks::layout(3, 2);
        let empty = PageState::empty(&layout);
        [&b""[..], b"ab", &[b'a', 0xE2], b"a\nbb"]
            .into_iter()
            .filter_map(|before| empty.appended(&layout, before).ok())
            .map(|page| Specified::value(page, store))
            .collect()
    }
}

/// Written as [`Page`] describes. Read back by its form, then built again
/// and compared: only the canonical term of a page decodes.
impl Encoding for Page {
    fn encode(page: &PageState, store: &mut TermStore) -> Typed<Self> {
        let (cells, cell, leading, cursor) = (page.cells, page.cell, page.leading, page.cursor);
        let line: Vec<Vec<Path>> =
            (0..cells.columns).map(|column| column_paths(cells, cell, leading, column)).collect();
        let rows: Vec<Vec<Path>> =
            (0..cells.rows).map(|row| row_paths(cells, cell, leading, row)).collect();
        let left = &line[cursor.column as usize..];
        let fields = [
            Display::encode(&page.canvas, store).term(),
            <List<CellColumn>>::encode(&line, store).term(),
            <List<CellColumn>>::encode(&left.to_vec(), store).term(),
            CellRow::encode(&rows[cursor.row as usize], store).term(),
            <List<CellRow>>::encode(&rows[cursor.row as usize + 1..].to_vec(), store).term(),
            <List<Byte>>::encode(&page.pending, store).term(),
        ];
        let selector = store.var(Index::ZERO);
        let body = store.app_many(selector, fields);
        Typed::assume(store.abs(body))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<PageState, DecodeError> {
        let error = |at: TermId| DecodeError::new(Self::signature(), Found::Body, at);
        let fields = fields(store, term)?;
        let canvas = Display::decode(store, fields[0])?;
        let line_list = <List<CellColumn>>::decode(store, fields[1])?;
        let left = <List<CellColumn>>::decode(store, fields[2])?;
        let row = CellRow::decode(store, fields[3])?;
        let below = <List<CellRow>>::decode(store, fields[4])?;
        let pending = <List<Byte>>::decode(store, fields[5])?;
        let shape = canvas.shape();
        let width = line_list.first().map(Vec::len).ok_or_else(|| error(fields[1]))?;
        let cell = u32::try_from(width)
            .ok()
            .zip(u32::try_from(row.len()).ok())
            .and_then(|(width, height)| GlyphSize::new(width, height))
            .ok_or_else(|| error(term))?;
        let count = |items: usize| u32::try_from(items).map_err(|_| error(term));
        // The cursor's row starts at pixel row `r · line`, and the rows from
        // it to the bottom, it and those below, are `H − r · line` high.
        let first = row
            .first()
            .and_then(|path| path.index_in(shape.rows))
            .ok_or_else(|| error(fields[3]))?;
        let below_and_this = count(below.len())? + 1;
        let line = (shape.rows - first) / below_and_this;
        let leading = line.checked_sub(cell.height()).map(Leading).ok_or_else(|| error(term))?;
        let cells = Shape { columns: count(line_list.len())?, rows: shape.rows / line.max(1) };
        let cursor = Cursor {
            column: count(line_list.len())?
                .checked_sub(count(left.len())?)
                .ok_or_else(|| error(term))?,
            row: cells.rows.checked_sub(below_and_this).ok_or_else(|| error(term))?,
        };
        if geometry(cells, cell, leading) != shape {
            return Err(error(term));
        }
        let page = PageState { cells, cell, leading, canvas, cursor, pending };
        let mut scratch = TermStore::new();
        let canonical = Self::encode(&page, &mut scratch).term();
        let copy = Importer::new().import(store, term, &mut scratch);
        if copy == canonical { Ok(page) } else { Err(error(term)) }
    }
}
