//! Programs of writes: many writes run on one display, one after another,
//! the display whole again between any two.

use std::fmt;

use lambda_term::{Importer, Index, Node, TermId, TermStore};

use super::path::Path;
use super::{Canvas, SAMPLE_SHAPE, written};
use crate::components::display::pixel::{self, PixelSize, Shade};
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

/// A program of writes, `λroot node. node R₁ R₂ …`: the selectors of every
/// write in order, two a write, the row's, with the column's two at the
/// row and the pixel at the column, all under the root of the display the
/// program is run on. The selectors are those of the lenses
/// [`Column`](super::Column) and [`Row`](super::Row) applied to the write's
/// function, already reduced: the column puts the pixel in place of the
/// old one, which it drops unread.
///
/// `display_run display program` is `λroot. program root (display root)`,
/// the root node applied to every selector in turn. Reduced in applicative
/// order, innermost first, a node rebuilt by a write is not applied to the
/// next write's selector until it is in normal form, so every write is
/// finished, the display whole, before the next one starts; and the
/// selectors left wait to the right of the display, which keeps its place.
pub struct Writes(());

impl TermType for Writes {
    type Value = Vec<Write>;

    fn signature() -> Signature {
        Signature::named("Writes")
    }
}

/// The selectors of `writes` in order, built under `depth` binders, the
/// outermost the root of the display.
pub(crate) fn selectors(store: &mut TermStore, writes: &[Write], depth: u32) -> Vec<TermId> {
    let mut selectors = Vec::with_capacity(2 * writes.len());
    for write in writes {
        let (first, second) = write.row.selectors(store, depth, &mut |store, place| {
            let given = place.old_cell(store);
            let (first, second) =
                write.column.selectors(store, place.depth, &mut |store, place| {
                    pixel::term::pixel(store, write.shade, place.depth - 1)
                });
            store.app_many(given, [first, second])
        });
        selectors.extend([first, second]);
    }
    selectors
}

/// The write a row's two selectors are the form of, or `None`. The form
/// only: the caller builds the program again and compares.
fn write_of(store: &TermStore, first: TermId, second: TermId) -> Option<Write> {
    let (row, at_row) = Path::of_selectors(store, first, second, 0)?;
    let Node::App(applied, second) = store.node(at_row) else { return None };
    let Node::App(_, first) = store.node(applied) else { return None };
    let (column, at_column) = Path::of_selectors(store, first, second, 1)?;
    let shade = pixel::shade_of(store, at_column)?;
    row.counts()?;
    column.counts()?;
    Some(Write { column, row, shade })
}

/// Written as [`Writes`] describes. Read back by its form, then built again
/// and compared: only the canonical term of a program decodes.
impl Encoding for Writes {
    fn encode(writes: &Vec<Write>, store: &mut TermStore) -> Typed<Self> {
        let selectors = selectors(store, writes, 2);
        let node = store.var(Index::ZERO);
        let body = store.app_many(node, selectors);
        Typed::assume(store.abs_many(2, body))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Vec<Write>, DecodeError> {
        let error = |found, at: TermId| DecodeError::new(Self::signature(), found, at);
        let Node::Abs(inner) = store.node(term) else {
            return Err(error(Found::Binders { expected: 2, found: 0 }, term));
        };
        let Node::Abs(mut body) = store.node(inner) else {
            return Err(error(Found::Binders { expected: 2, found: 1 }, term));
        };
        let mut arguments = Vec::new();
        while let Node::App(function, argument) = store.node(body) {
            arguments.push(argument);
            body = function;
        }
        arguments.reverse();
        if store.node(body) != Node::Var(Index::ZERO) || arguments.len() % 2 != 0 {
            return Err(error(Found::Body, term));
        }
        let mut writes = Vec::with_capacity(arguments.len() / 2);
        for (position, pair) in arguments.chunks(2).enumerate() {
            let write = write_of(store, pair[0], pair[1])
                .ok_or_else(|| error(Found::Body, pair[0]).within(DecodeStep::Element(position)))?;
            writes.push(write);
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
