//! A canvas on an interleaved display: a blank display whose pixels a term
//! lights one at a time, without a font or cells, and the term that holds
//! what drawing needs.

use std::fmt;

use lambda_term::{NodeLimit, TermStore};

use super::super::grid::{Position, Shape};
use super::super::text::build::Terms;
use super::bits::Bits;
use super::layout::Layout;
use super::pieces::{Rods, every_rod, list, record, template, truth};
use super::term::Distinct;
use crate::components::text::token::TooManyNodes;
use crate::encoding::build::Nodes;
use crate::reference::Specified;
use crate::typed::{Signature, TermType, Typed};

/// A pixel that is not on the canvas a drawing was asked of.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OffTheCanvas {
    /// The pixel's column.
    pub column: u64,
    /// The pixel's row.
    pub row: u64,
    /// The canvas's columns and rows of pixels.
    pub shape: Shape,
}

impl fmt::Display for OffTheCanvas {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "the pixel at column {}, row {} is off a canvas of {}",
            self.column, self.row, self.shape
        )
    }
}

impl std::error::Error for OffTheCanvas {}

impl Layout {
    /// The display of this layout with the pixels at `positions` lit,
    /// each a column and a row counted from the top left: what
    /// `display_interleaved_draw` draws on its canvas. A pixel lit twice
    /// stays lit.
    ///
    /// # Errors
    ///
    /// Fails with the first position off the canvas.
    pub fn drawn(self, positions: &[(u64, u64)]) -> Result<Bits, OffTheCanvas> {
        let mut bits = Bits::off(self);
        for &(column, row) in positions {
            let off = OffTheCanvas { column, row, shape: self.shape() };
            let position = Position {
                column: u32::try_from(column).map_err(|_| off)?,
                row: u32::try_from(row).map_err(|_| off)?,
            };
            bits.set(position, true).map_err(|_| off)?;
        }
        Ok(bits)
    }

    /// The most nodes the canvas's term adds to a store: every piece
    /// counted once where it is shared by what it is, more often where it
    /// is shared only by being the same term.
    #[must_use]
    pub fn canvas_nodes(self) -> u64 {
        let mut count = Distinct(0);
        build(self, &mut count);
        count.0
    }

    /// The term of a canvas of this layout, as [`InterleavedCanvas`]
    /// describes.
    ///
    /// # Errors
    ///
    /// Fails with [`TooManyNodes`], having made nothing, if the term would
    /// take more nodes than `limit` ([`canvas_nodes`](Self::canvas_nodes)):
    /// its rods grow with the rows of the display and its height in
    /// pixels, its template with the slots of every column.
    pub fn canvas(
        self,
        store: &mut TermStore,
        limit: NodeLimit,
    ) -> Result<Specified<InterleavedCanvas>, TooManyNodes> {
        let nodes = self.canvas_nodes();
        if !limit.allows(nodes) {
            return Err(TooManyNodes {
                nodes: usize::try_from(nodes).unwrap_or(usize::MAX),
                limit,
            });
        }
        let term = build(self, store);
        Ok(Specified::new(Typed::assume(term), self))
    }
}

/// The canvas of `layout` made with `nodes`.
fn build<N: Nodes>(layout: Layout, nodes: &mut N) -> N::Node {
    let shape = layout.shape();
    let mut terms = Terms::new(nodes);
    let rods = Rods::new(&mut terms, layout, &every_rod(layout));
    let [starts, feeds] = rods.tables(&mut terms, layout);
    let off = truth(&mut terms, false);
    let bits = list(&mut terms, &vec![off; shape.rows as usize]);
    let feed = rods.column_feed(&mut terms, layout, &[]);
    let column = record(&mut terms, &[bits, feed]);
    let columns = list(&mut terms, &vec![column; shape.columns as usize]);
    let template = template(&mut terms, layout);
    record(&mut terms, &[columns, starts, feeds, template])
}

/// A canvas on an interleaved display as a term,
/// `λs. s COLUMNS STARTS ZS TEMPLATE`:
///
/// * `COLUMNS`, the list of the display's columns of pixels, each
///   `λs. s BITS FEED`, its bits from the top, all off, and its feed of
///   neutral rods, as a column of a terminal's state is;
/// * `STARTS` and `ZS`, the tables a column's runs are found with, as a
///   terminal's;
/// * `TEMPLATE`, the display with a hole for every rod of every column.
///
/// `display_interleaved_draw canvas positions` lights each position's bit
/// in its column, finds the column's runs again, and hands every column's
/// rods to the template, whose last hole filled leaves the display. The
/// native value is the display's [`Layout`]; the term is made by
/// [`Layout::canvas`] and not decoded.
pub struct InterleavedCanvas(());

impl TermType for InterleavedCanvas {
    type Value = Layout;

    fn signature() -> Signature {
        Signature::named("InterleavedCanvas")
    }
}
