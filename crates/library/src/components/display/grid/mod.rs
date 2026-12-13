//! The grid: pixels in rows, one term, a ribbon of rows in its diagram.
//!
//! A display of `columns × rows` pixels is `λd. ROWS`, and `ROWS` and every
//! row are *pre-order tries*: a node is `λs. s CELL C1 C2`, its own cell
//! first, then up to two children, the first holding the larger half of the
//! cells after it. A diagram draws a node's selector just before its cell,
//! so exactly one selector stands before every pixel and every row: the
//! pixels of a row are one pitch apart and the rows one period apart, and
//! the picture cut into as many bands as there are rows
//! (`lambda diagram --bands=ROWS`) shows them stacked, each band one row.
//!
//! A node's cell is wrapped in as many binders as its level is short of the
//! deepest level of its trie, `λ^{L − level}. cell`, so that every pixel sits
//! under the same binders: the pixel is one term wherever it stands, and
//! its texture lies in the same bands of the picture as every other's. The
//! lines of those binders and of the nodes' selectors are drawn above the
//! pixels, the links of the nodes below: the tries show there, and nowhere
//! between two pixels but as the selector's stem.
//!
//! [`Canvas`] is the native value, [`Display`] its type as a term, and
//! [`read`] reads a canvas back from the picture of its term, pixel by
//! pixel, from the slots its texture shows.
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
mod read;
#[cfg(test)]
mod tests;
pub(crate) mod trie;

use std::collections::HashMap;

use lambda_term::{Importer, Index, Node, TermId, TermStore};

pub use self::canvas::{Canvas, CanvasError, Position, Shape};
pub use self::read::{ReadError, read};
use super::pixel::{self, Shade};
use crate::encoding::{DecodeError, DecodeStep, Encoding, Found};
use crate::reference::{Sampled, Specified};
use crate::typed::{Signature, TermType, Typed};

/// A display as a term: `λd.` a pre-order trie of rows, each a pre-order
/// trie of pixels. Its native value is a [`Canvas`].
pub struct Display(());

impl TermType for Display {
    type Value = Canvas;

    fn signature() -> Signature {
        Signature::named("Display")
    }
}

/// The binders between the root `d` of a display of `shape` and each of
/// its pixels: every node and wrapper of both tries.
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
fn trie_cells(store: &TermStore, root: TermId) -> Option<Vec<(u32, TermId)>> {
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
fn unwrap(store: &TermStore, mut cell: TermId, binders: u32) -> Option<TermId> {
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
        let depth = pixel_depth(shape);
        let mut pixels: HashMap<Shade, TermId> = HashMap::new();
        let mut rows = Vec::with_capacity(shape.rows as usize);
        for row in 0..shape.rows {
            let cells: Vec<TermId> = (0..shape.columns)
                .map(|column| {
                    let shade = canvas.shade(Position { column, row });
                    *pixels.entry(shade).or_insert_with(|| pixel::term::pixel(store, shade, depth))
                })
                .collect();
            rows.push(trie_term(store, &cells));
        }
        let rows = trie_term(store, &rows);
        Typed::assume(store.abs(rows))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Canvas, DecodeError> {
        let error = |found, at: TermId| DecodeError::new(Self::signature(), found, at);
        let Node::Abs(root) = store.node(term) else {
            return Err(error(Found::Binders { expected: 1, found: 0 }, term));
        };
        let rows = trie_cells(store, root).ok_or_else(|| error(Found::Body, root))?;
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
                let shade = unwrap(store, wrapped, height - level)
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

/// Displays of size two: one pixel, a row, a column and a small checkerboard.
impl Sampled for Display {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let Ok(size) = pixel::PixelSize::new(2) else { return Vec::new() };
        let (empty, full) = (Shade::empty(size), Shade::full(size));
        let shapes = [(1, 1), (3, 1), (1, 3), (3, 2)];
        shapes
            .into_iter()
            .filter_map(|(columns, rows)| {
                let shape = Shape { columns, rows };
                let shades = (0..rows)
                    .flat_map(|row| (0..columns).map(move |column| (column + row) % 2 == 0))
                    .map(|light| if light { full } else { empty })
                    .collect();
                Canvas::new(shape, shades).ok()
            })
            .map(|canvas| Specified::value(canvas, store))
            .collect()
    }
}
