//! The grid: pixels in rows, one term, a ribbon of rows in its diagram.
//!
//! A display of `columns × rows` pixels is a closed term, the trie of its
//! rows, and that trie and every row are *pre-order tries*: a node is
//! `λs. s CELL C1 C2`, its own cell first, then up to two children, the
//! first holding the larger half of the cells after it. A pixel is the
//! closed term of its [`Pixel`], `λd. PIXEL`, its keeper bound by its own
//! `d`. A diagram draws a node's selector just before its cell,
//! so exactly one selector stands before every pixel and every row: the
//! pixels of a row are one pitch apart and the rows one period apart, and
//! the picture cut into as many bands as there are rows
//! (`lambda diagram --bands=ROWS`) shows them stacked, each band one row.
//!
//! A node's cell is wrapped in as many binders as its level is short of the
//! deepest level of its trie, `λ^{L − level}. cell`, so that every pixel sits
//! under the same binders and its texture lies in the same bands of the
//! picture as every other's. The lines of those binders and of the nodes'
//! selectors are drawn above the pixels, the links of the nodes below: the
//! tries show there, and nowhere between two pixels but as the selector's
//! stem. Nothing in a display is bound outside it, so a display that has
//! been written to is a value that a lazy evaluator holds as it is, and
//! not a function it never looks inside.
//!
//! [`Canvas`] is the native value, [`Display`] its type as a term, and
//! [`read`] reads a canvas back from the picture of its term, pixel by
//! pixel, from the slots its texture shows. [`screen`] cuts the same
//! picture into the display as it is meant to be seen: every pixel's cell,
//! [`cell_side`] picture pixels a side, put in its column and row.
//!
//! # Why a ribbon
//!
//! No term draws its pixels as a grid. Read from the top, every column of
//! a diagram is lined in every row down to some row, by the binders above
//! its occurrence and then by its stem, and below that row it holds only
//! the links of applications. Two subterms share columns only if one holds
//! the other, so a pixel drawn under another, unless it is made of links
//! alone, hangs below lines that cross the pixel above, lit or not. The
//! links over one column belong to applications nested in each other's
//! functions, whose arguments stand side by side to their right, each
//! taking four columns at the least and reaching down to its own link. A
//! grid of independent pixels with empty cells is therefore a comb: a pixel
//! is a dash, and every column of pixels has a ladder of arguments beside
//! it. So the rows lie side by side, and [`screen`] stacks them.
//!
//! # Writing
//!
//! `display_write display column row pixel` is the display with one pixel
//! replaced. A [`Column`] and a [`Row`] are [`Path`]s written as lenses:
//! the way to a cell of a trie, as a term that takes apart and builds again
//! only the nodes on that way, in continuation-passing style, so that the
//! nodes a write builds are values when it is done. A write therefore
//! costs a few beta-steps a level of each trie, a logarithm of the side,
//! whatever the pixels are and however large; the laws of the group state
//! it. The old pixel is dropped unread and the rest of the display is
//! shared.
//!
//! `display_run display writes` runs a program of [`Writes`], one after
//! another, and is the term to watch a display being written in: the
//! display stands first, whole between any two writes, and the writes
//! still to come wait to its right. During a write the nodes on its way
//! are taken apart, the child on the way first, the fields left behind
//! waiting in the write's continuations to the right of it, and built
//! again from the bottom up; the display is whole again when the last of
//! them is.
//!
//! ```
//! use lambda_diagram::draw;
//! use lambda_library::components::display::grid::{Canvas, Display, Position, Shape, read};
//! use lambda_library::components::display::pixel::{PixelSize, Shade};
//! use lambda_library::encoding::Encoding;
//! use lambda_term::TermStore;
//!
//! let size = PixelSize::new(2)?;
//! let shape = Shape { columns: 3, rows: 2 };
//! let mut canvas = Canvas::filled(shape, Shade::empty(size))?;
//! canvas.set(Position { column: 1, row: 1 }, Shade::full(size))?;
//!
//! let mut store = TermStore::new();
//! let term = Display::encode(&canvas, &mut store).term();
//! assert_eq!(Display::decode(&store, term).as_ref(), Ok(&canvas));
//! let picture = draw(&store, term)?;
//! assert_eq!(read(&picture, size, shape).as_ref(), Ok(&canvas));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod canvas;
mod laws;
mod path;
mod program;
mod read;
mod screen;
#[cfg(test)]
mod tests;
pub(crate) mod trie;

use std::collections::HashMap;

use lambda_term::{Importer, Index, Node, TermId, TermStore};

pub use self::canvas::{Canvas, CanvasError, Position, Shape};
use self::path::LensKind;
pub use self::path::{NoSuchCell, Path, Step, Turn};
pub use self::program::{Write, Writes, run};
pub use self::read::{ReadError, read};
pub use self::screen::{
    ScreenError, box_average, cell_origin, cell_side, screen, screen_dimensions,
};
use super::pixel::{self, Pixel, Shade};
use crate::component_group;
use crate::components::Naming;
use crate::encoding::{DecodeError, DecodeStep, Encoding, Found};
use crate::reference::native::curried;
use crate::reference::{Sampled, Specified};
use crate::typed::{Function2, Function4, Signature, TermType, Typed};

/// A display as a term: a pre-order trie of rows, each a pre-order trie of
/// closed pixels. Its native value is a [`Canvas`].
pub struct Display(());

impl TermType for Display {
    type Value = Canvas;

    fn signature() -> Signature {
        Signature::named("Display")
    }
}

/// The binders above the own binder `d` of each pixel of a display of
/// `shape`: every node and wrapper of both tries. A pixel's picture in a
/// display is its picture alone moved down by as many bands.
pub(crate) fn pixel_depth(shape: Shape) -> u32 {
    trie::height(shape.columns as usize) + trie::height(shape.rows as usize) + 2
}

/// The pre-order trie of `cells`: `λs. s (λ^{L − level}. cell) C1 C2`.
fn trie_term(store: &mut TermStore, cells: &[TermId]) -> TermId {
    let nodes = trie::nodes(cells.len());
    let deepest = trie::height(cells.len());
    let mut built: Vec<TermId> = Vec::with_capacity(cells.len());
    for (position, node) in nodes.iter().enumerate().rev() {
        let cell = store.abs_many(deepest - node.level, cells[position]);
        let selector = store.var(Index::ZERO);
        let mut body = store.app(selector, cell);
        for child in [node.first, node.second].into_iter().flatten() {
            // Children come later in pre-order and were built earlier.
            let child = built[cells.len() - 1 - child];
            body = store.app(body, child);
        }
        built.push(store.abs(body));
    }
    *built.last().expect("a trie has a cell")
}

/// The cells of a pre-order trie in pre-order, each with its node's level,
/// or `None` if the term is not of that form.
pub(crate) fn trie_cells(store: &TermStore, root: TermId) -> Option<Vec<(u32, TermId)>> {
    let mut cells = Vec::new();
    let mut pending = vec![(root, 0)];
    while let Some((node, level)) = pending.pop() {
        let Node::Abs(body) = store.node(node) else { return None };
        let mut arguments = Vec::with_capacity(3);
        let mut head = body;
        while let Node::App(function, argument) = store.node(head) {
            arguments.push(argument);
            head = function;
        }
        if store.node(head) != Node::Var(Index::ZERO) || !(1..=3).contains(&arguments.len()) {
            return None;
        }
        arguments.reverse();
        cells.push((level, arguments[0]));
        pending.extend(arguments[1..].iter().rev().map(|&child| (child, level + 1)));
    }
    Some(cells)
}

/// The cell inside its wrapper of `binders` binders.
pub(crate) fn unwrap(store: &TermStore, mut cell: TermId, binders: u32) -> Option<TermId> {
    for _ in 0..binders {
        let Node::Abs(body) = store.node(cell) else { return None };
        cell = body;
    }
    Some(cell)
}

/// Written as [`Display`] describes, each shade's pixel built once. Read
/// back by its form, then built again and compared: only the canonical term
/// of a canvas decodes.
impl Encoding for Display {
    fn encode(canvas: &Canvas, store: &mut TermStore) -> Typed<Self> {
        let shape = canvas.shape();
        let mut pixels: HashMap<Shade, TermId> = HashMap::new();
        let mut rows = Vec::with_capacity(shape.rows as usize);
        for row in 0..shape.rows {
            let cells: Vec<TermId> = (0..shape.columns)
                .map(|column| {
                    let shade = canvas.shade(Position { column, row });
                    *pixels.entry(shade).or_insert_with(|| Pixel::encode(&shade, store).term())
                })
                .collect();
            rows.push(trie_term(store, &cells));
        }
        Typed::assume(trie_term(store, &rows))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Canvas, DecodeError> {
        let error = |found, at: TermId| DecodeError::new(Self::signature(), found, at);
        let rows = trie_cells(store, term).ok_or_else(|| error(Found::Body, term))?;
        let row_height = trie::height(rows.len());
        let mut shades = Vec::new();
        let mut columns = None;
        for (position, &(level, wrapped)) in rows.iter().enumerate() {
            let within = |found| error(found, wrapped).within(DecodeStep::Element(position));
            let row =
                unwrap(store, wrapped, row_height - level).ok_or_else(|| within(Found::Body))?;
            let cells = trie_cells(store, row).ok_or_else(|| within(Found::Body))?;
            let expected = *columns.get_or_insert(cells.len());
            if cells.len() != expected {
                return Err(within(Found::Length {
                    expected: expected as u64,
                    found: cells.len() as u64,
                }));
            }
            let height = trie::height(cells.len());
            for (level, wrapped) in cells {
                let shade = unwrap(store, wrapped, height - level + 1)
                    .and_then(|pixel| pixel::shade_of(store, pixel))
                    .ok_or_else(|| within(Found::Body))?;
                shades.push(shade);
            }
        }
        let shape = Shape {
            columns: u32::try_from(columns.unwrap_or(0)).map_err(|_| error(Found::Body, term))?,
            rows: u32::try_from(rows.len()).map_err(|_| error(Found::Body, term))?,
        };
        let canvas = Canvas::new(shape, shades).map_err(|_| error(Found::Body, term))?;
        let mut scratch = TermStore::new();
        let canonical = Self::encode(&canvas, &mut scratch).term();
        let copy = Importer::new().import(store, term, &mut scratch);
        if copy == canonical { Ok(canvas) } else { Err(error(Found::Body, term)) }
    }
}

/// The shape every sample of a [`Display`], a [`Column`] and a [`Row`] has,
/// so that every column and row sampled is on every display sampled.
const SAMPLE_SHAPE: Shape = Shape { columns: 3, rows: 2 };

/// Displays of three by two pixels of the smallest size: empty, full, a
/// checkerboard and every shade of the ladder in turn.
impl Sampled for Display {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let Ok(size) = pixel::PixelSize::new(pixel::PixelSize::MIN) else { return Vec::new() };
        let ladder = size.ladder();
        let (empty, full) = (Shade::empty(size), Shade::full(size));
        let pixels = SAMPLE_SHAPE.pixels() as usize;
        let canvases = [
            vec![empty; pixels],
            vec![full; pixels],
            (0..pixels).map(|index| if index % 2 == 0 { full } else { empty }).collect(),
            (0..pixels).map(|index| ladder[(3 * index + 1) % ladder.len()]).collect(),
        ];
        canvases
            .into_iter()
            .filter_map(|shades| Canvas::new(SAMPLE_SHAPE, shades).ok())
            .map(|canvas| Specified::value(canvas, store))
            .collect()
    }
}

/// A column of a display as a term: the [`Path`] to it in the trie of a
/// row, written as its lens that sets a pixel: `column pixel row k` hands
/// `k` the row with the pixel in that column.
pub struct Column(());

/// A row of a display as a term: the [`Path`] to it in the trie of the
/// rows, written as its lens that changes a row: `row f rows k` hands `k`
/// the trie of rows with that row changed by `f`, which is given the row
/// and a continuation to hand the new one to.
pub struct Row(());

macro_rules! lens_type {
    ($type:ident, $name:literal, $kind:expr, $count:expr) => {
        impl TermType for $type {
            type Value = Path;

            fn signature() -> Signature {
                Signature::named($name)
            }
        }

        /// Written as its lens. Read back by its form, then built again and
        /// compared, and only if some trie has the path.
        impl Encoding for $type {
            fn encode(path: &Path, store: &mut TermStore) -> Typed<Self> {
                Typed::assume(path.lens(store, $kind))
            }

            fn decode(store: &TermStore, term: TermId) -> Result<Path, DecodeError> {
                let error = DecodeError::new(Self::signature(), Found::Body, term);
                let path = Path::of_lens(store, term).ok_or_else(|| error.clone())?;
                path.counts().ok_or_else(|| error.clone())?;
                let mut scratch = TermStore::new();
                let canonical = path.lens(&mut scratch, $kind);
                let copy = Importer::new().import(store, term, &mut scratch);
                if copy == canonical { Ok(path) } else { Err(error) }
            }
        }

        /// Every one of the samples of a [`Display`].
        impl Sampled for $type {
            fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
                let count: u32 = $count;
                (0..count)
                    .filter_map(|index| Path::to(index, count).ok())
                    .map(|path| Specified::value(path, store))
                    .collect()
            }
        }
    };
}

lens_type!(Column, "Column", LensKind::Set, SAMPLE_SHAPE.columns);
lens_type!(Row, "Row", LensKind::Change, SAMPLE_SHAPE.rows);

/// `canvas` with the pixel at `column` and `row` set to `shade`, if the
/// paths lead to a pixel of its shape and the shade is of its size: the
/// meaning of `display_write`.
pub fn written(mut canvas: Canvas, column: &Path, row: &Path, shade: Shade) -> Option<Canvas> {
    let shape = canvas.shape();
    let position =
        Position { column: column.index_in(shape.columns)?, row: row.index_in(shape.rows)? };
    canvas.set(position, shade).ok()?;
    Some(canvas)
}

component_group! {
    /// Writing into a display: a pixel at a time, at a column and a row.
    pub struct DisplayGrid {
        family: "display",
        group: "grid",
        names: Naming::Prefixed(&["display"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `display_write display column row pixel`: the display with the
    /// pixel at the column and the row replaced.
    write = "display_write": Function4<Display, Column, Row, Pixel, Display>
        => curried(|canvas: Canvas, column: Path, row: Path, shade: Shade| {
            written(canvas, &column, &row, shade)
        });

    /// `display_run display writes`: the display after every write of the
    /// program in turn.
    run = "display_run": Function2<Display, Writes, Display>
        => curried(|canvas: Canvas, writes: Vec<Write>| run(canvas, &writes));
}
