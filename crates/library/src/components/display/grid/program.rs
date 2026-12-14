//! Programs of writes: many writes run on one display, one after another,
//! the display whole again between any two.

use std::fmt;

use lambda_term::{Importer, Index, Node, TermId, TermStore};

use super::path::Path;
use super::{Canvas, SAMPLE_SHAPE, written};
use crate::components::display::pixel::{Pixel, PixelSize, Shade};
use crate::encoding::{DecodeError, DecodeStep, Encoding, Found};
use crate::reference::{Sampled, Specified};
use crate::typed::{Signature, TermType, Typed};

/// One write of a program: a shade and the place it goes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Write {
    /// The column: the way to the pixel in the trie of its row.
    pub column: Path,
    /// The row: the way to it in the trie of rows.
    pub row: Path,
    /// What the pixel shows after the write.
    pub shade: Shade,
}

impl fmt::Display for Write {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} at column {}, row {}", self.shade, self.column, self.row)
    }
}

/// A program of writes, `λn. n R₁ R₂ (λn. n R₃ R₄ (… (λn. n)))`: the
/// selectors of every write in order, two a write, the row's, with the
/// column's two at the row and the pixel at the column, each write handing
/// the display it makes to the rest of the program. The selectors are
/// those of the lenses [`Column`](super::Column) and [`Row`](super::Row)
/// applied to the write's pixel, already reduced: the column puts the
/// pixel in place of the old one, which it drops unread.
///
/// `display_run display program` is `program display`: the root node
/// applied to the first write's selectors, and the display it hands on to
/// the next write's. Every write is finished, the display a value and
/// whole, before the next one starts, whatever the order of reduction; and
/// the writes left wait to the right of the display.
pub struct Writes(());

impl TermType for Writes {
    type Value = Vec<Write>;

    fn signature() -> Signature {
        Signature::named("Writes")
    }
}

/// The two selectors of `write`, built under `depth` binders.
pub(crate) fn write_selectors(
    store: &mut TermStore,
    write: &Write,
    depth: u32,
) -> (TermId, TermId) {
    let pixel = Pixel::encode(&write.shade, store).term();
    write.row.selectors(store, depth, &mut |store, place| {
        let (first, second) = write
            .column
            .selectors(store, place.depth, &mut |store, place| place.handed_on(store, 0, pixel));
        let old = place.old_cell(store);
        let rebuilt = place.rebuilt(store);
        store.app_many(old, [first, second, rebuilt])
    })
}

/// The program of `writes`, as [`Writes`] describes.
pub(crate) fn program(store: &mut TermStore, writes: &[Write]) -> TermId {
    let mut rest = {
        let variable = store.var(Index::ZERO);
        store.abs(variable)
    };
    for (position, write) in writes.iter().enumerate().rev() {
        let depth = u32::try_from(position).expect("a program has fewer than 2^32 writes") + 1;
        let (first, second) = write_selectors(store, write, depth);
        let node = store.var(Index::ZERO);
        let body = store.app_many(node, [first, second, rest]);
        rest = store.abs(body);
    }
    rest
}

/// The write a row's two selectors are the form of, or `None`. The form
/// only: the caller builds the program again and compares.
fn write_of(store: &TermStore, first: TermId, second: TermId) -> Option<Write> {
    let (row, at_row, _) = Path::of_selectors(store, first, second, 0)?;
    let mut arguments = Vec::new();
    let mut head = at_row;
    while let Node::App(function, argument) = store.node(head) {
        arguments.push(argument);
        head = function;
    }
    arguments.reverse();
    let wrappers = row.wrappers() as usize;
    let (&first, &second) = (arguments.get(wrappers)?, arguments.get(wrappers + 1)?);
    let (column, _, pixel) = Path::of_selectors(store, first, second, 2)?;
    let shade = Pixel::decode(store, pixel).ok()?;
    row.counts()?;
    column.counts()?;
    Some(Write { column, row, shade })
}

/// Written as [`Writes`] describes. Read back by its form, then built again
/// and compared: only the canonical term of a program decodes.
impl Encoding for Writes {
    fn encode(writes: &Vec<Write>, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(program(store, writes))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Vec<Write>, DecodeError> {
        let error = |found, at: TermId| DecodeError::new(Self::signature(), found, at);
        let mut writes = Vec::new();
        let mut rest = term;
        loop {
            let Node::Abs(body) = store.node(rest) else {
                return Err(error(Found::Binders { expected: 1, found: 0 }, rest));
            };
            if store.node(body) == Node::Var(Index::ZERO) {
                break;
            }
            let found = || error(Found::Body, body).within(DecodeStep::Element(writes.len()));
            let Node::App(applied, next) = store.node(body) else { return Err(found()) };
            let Node::App(applied, second) = store.node(applied) else { return Err(found()) };
            let Node::App(node, first) = store.node(applied) else { return Err(found()) };
            if store.node(node) != Node::Var(Index::ZERO) {
                return Err(found());
            }
            writes.push(write_of(store, first, second).ok_or_else(found)?);
            rest = next;
        }
        let mut scratch = TermStore::new();
        let canonical = Self::encode(&writes, &mut scratch).term();
        let copy = Importer::new().import(store, term, &mut scratch);
        if copy == canonical { Ok(writes) } else { Err(error(Found::Body, term)) }
    }
}

/// No writes, one, and three that write one place twice, all on the shape
/// of the samples of a [`Display`](super::Display).
impl Sampled for Writes {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let Ok(size) = PixelSize::new(PixelSize::MIN) else { return Vec::new() };
        let write = |column: u32, row: u32, shade: Shade| {
            Some(Write {
                column: Path::to(column, SAMPLE_SHAPE.columns).ok()?,
                row: Path::to(row, SAMPLE_SHAPE.rows).ok()?,
                shade,
            })
        };
        let ladder = size.ladder();
        let middle = ladder[ladder.len() / 2];
        let programs: Vec<Option<Vec<Write>>> = vec![
            Some(Vec::new()),
            [write(0, 0, Shade::full(size))].into_iter().collect(),
            [write(2, 1, Shade::full(size)), write(1, 0, middle), write(2, 1, Shade::empty(size))]
                .into_iter()
                .collect(),
        ];
        programs.into_iter().flatten().map(|program| Specified::value(program, store)).collect()
    }
}

/// The canvas after every write of the program in turn, or `None` if one of
/// them is off it.
#[must_use]
pub fn run(canvas: Canvas, writes: &[Write]) -> Option<Canvas> {
    writes
        .iter()
        .try_fold(canvas, |canvas, write| written(canvas, &write.column, &write.row, write.shade))
}
