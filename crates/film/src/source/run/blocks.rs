//! A display's diagram averaged over blocks of a cycle's side, each lit
//! as its share of the diagram's pixels.

use lambda_diagram::{Column, Layouter, PixelLimit, Row};
use lambda_library::components::display::grid::Shape;
use lambda_library::components::display::interleaved::{
    InterleavedPage, Layout, OFF_BRIGHTNESS, ON_BRIGHTNESS,
};
use lambda_term::{TermId, TermStore};

use super::{RunStage, failed};
use crate::source::SourceError;

/// How a block of a page's display is lit, as whole counts of the pixels
/// of its diagram: those it lights, of all it has, and those the block of
/// an unlit pixel of the display lights and a lit one's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BlockLevel {
    /// The pixels it lights.
    pub lit: u128,
    /// The pixels it has.
    pub area: u128,
    /// The pixels the block of an unlit pixel lights, `K₀`.
    pub off: u128,
    /// The pixels the block of a lit pixel lights, `K₁`.
    pub on: u128,
}

impl BlockLevel {
    /// The share of its pixels it lights.
    #[must_use]
    pub fn density(self) -> f64 {
        #[expect(clippy::cast_precision_loss, reason = "a share to show")]
        let (lit, area) = (self.lit as f64, self.area as f64);
        lit / area
    }

    /// How bright the display's fixed calibration shows it, from 0 to 1,
    /// as the library does: an unlit pixel's block at three eighths, a lit
    /// one's at five eighths, never black or white, and every other count
    /// in proportion, `clip(3/8 + (n − K₀)/(K₁ − K₀)/4, 0, 1)`.
    #[must_use]
    pub fn calibrated(self) -> f64 {
        #[expect(clippy::cast_precision_loss, reason = "a brightness to show")]
        let (lit, off, on) = (self.lit as f64, self.off as f64, self.on as f64);
        let steps = (lit - off) / (on - off);
        (OFF_BRIGHTNESS + steps * (ON_BRIGHTNESS - OFF_BRIGHTNESS)).clamp(0.0, 1.0)
    }

    /// How bright it shows at full contrast, from 0 to 1: an unlit pixel's
    /// block black, a lit one's at full, every other count in proportion,
    /// `clip((n − K₀)/(K₁ − K₀), 0, 1)`.
    #[must_use]
    pub fn full(self) -> f64 {
        #[expect(clippy::cast_precision_loss, reason = "a brightness to show")]
        let (lit, off, on) = (self.lit as f64, self.off as f64, self.on as f64);
        ((lit - off) / (on - off)).clamp(0.0, 1.0)
    }

    /// Whether it shows a lit pixel: it lights more than halfway from the
    /// count of an unlit pixel's block to a lit one's.
    #[must_use]
    pub const fn is_lit(self) -> bool {
        2 * self.lit > self.off + self.on
    }
}

/// A display's diagram averaged over blocks of a cycle's side: counted on
/// the graph by the display's own averaging frame, whose blocks start
/// where the grid does, so that each block of the grid lies inside one
/// pixel of the display and holds exactly that pixel's count of lit
/// pixels. The blocks around the grid, above it the line of its binder,
/// beside and below it the ends of its rods and its links, are kept apart.
#[derive(Clone, PartialEq, Debug)]
pub struct Blocks {
    /// The grid's blocks across and down: the display's pixels, times its
    /// cycles a pixel.
    pub shape: Shape,
    /// The side of a block, in pixels of the diagram.
    pub side: u32,
    /// Every block of the grid, row after row.
    pub levels: Vec<BlockLevel>,
    /// The blocks of the whole diagram across and down, the grid's among
    /// them, its first block the first of theirs across and `above` of
    /// them down.
    pub whole: Shape,
    /// The rows of blocks above the grid's first.
    pub above: u32,
    /// Every block of the whole diagram, row after row.
    pub diagram: Vec<BlockLevel>,
    /// Where the diagram lies, in pixels of the diagram from the grid's
    /// top left: its left, top, right and bottom edges.
    pub bounds: (f64, f64, f64, f64),
}

impl Blocks {
    /// The blocks of `display`, a display of `layout` in `store`, counted
    /// by `layouter`.
    ///
    /// # Errors
    ///
    /// Fails if `display` cannot be laid out.
    pub fn of(
        layouter: &mut Layouter,
        store: &TermStore,
        display: TermId,
        layout: Layout,
    ) -> Result<Self, lambda_diagram::Error> {
        let side = layout.calibration_side();
        let frame = layout.averaging(side);
        let coverages = layouter.frame_coverage(store, display, frame, PixelLimit::UNLIMITED)?;
        // The rows of blocks above the grid's first hold the line of its
        // binder.
        let origin = layout.display_origin().row.get();
        let above = origin.div_ceil(side.get());
        let grid = layout.display_dimensions();
        let shape =
            Shape { columns: grid.width.get() / side.get(), rows: grid.height.get() / side.get() };
        let whole =
            Shape { columns: frame.dimensions.width.get(), rows: frame.dimensions.height.get() };
        let (off, on) = (layout.block_density(false), layout.block_density(true));
        let level = |column: u32, row: u32| {
            let coverage = coverages
                .get(Column::new(column), Row::new(row))
                .expect("the frame covers the diagram");
            BlockLevel {
                lit: coverage.lit(),
                area: coverage.area(),
                off: u128::from(off.lit),
                on: u128::from(on.lit),
            }
        };
        let every = |shape: Shape| {
            (0..shape.rows).flat_map(move |row| (0..shape.columns).map(move |column| (column, row)))
        };
        let levels = every(shape).map(|(column, row)| level(column, above + row)).collect();
        let diagram = every(whole).map(|(column, row)| level(column, row)).collect();
        let dimensions = layout.dimensions();
        let bounds = (
            0.0,
            -f64::from(origin),
            f64::from(dimensions.width.get()),
            f64::from(dimensions.height.get()) - f64::from(origin),
        );
        Ok(Self { shape, side: side.get(), levels, whole, above, diagram, bounds })
    }

    /// How wide and high the grid is, in pixels of the diagram.
    #[must_use]
    pub fn size(&self) -> (f64, f64) {
        let side = f64::from(self.side);
        (f64::from(self.shape.columns) * side, f64::from(self.shape.rows) * side)
    }

    /// Every block of the whole diagram: where it lies against the grid,
    /// and its box in pixels of the diagram from the grid's top left, cut
    /// to the diagram, with how it is lit.
    pub fn boxes(&self) -> impl Iterator<Item = (BlockPlace, (f64, f64, f64, f64), BlockLevel)> {
        let side = f64::from(self.side);
        let (left, top, right, bottom) = self.bounds;
        self.diagram.iter().enumerate().map(move |(index, &level)| {
            let index = u32::try_from(index).expect("a diagram's blocks");
            let (column, row) = (index % self.whole.columns, index / self.whole.columns);
            let place = match row.checked_sub(self.above) {
                _ if column >= self.shape.columns => BlockPlace::Around,
                None => BlockPlace::Around,
                Some(row) if row < self.shape.rows => {
                    BlockPlace::Grid((row * self.shape.columns + column) as usize)
                }
                Some(_) => BlockPlace::Below,
            };
            let (x, y) =
                (f64::from(column) * side, (f64::from(row) - f64::from(self.above)) * side);
            let cut = (x.max(left), y.max(top), (x + side).min(right), (y + side).min(bottom));
            (place, cut, level)
        })
    }
}

/// Where a block of a display's diagram lies against the display's grid.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlockPlace {
    /// On the grid: its place among the grid's blocks, row after row.
    Grid(usize),
    /// Below the grid, under its columns: the band of the diagram beneath
    /// its pixels.
    Below,
    /// Above the grid, where the line of its binder runs, or to its right.
    Around,
}

/// The blocks of the display of `page`, a page of `layout` in `store`,
/// counted by `layouter`.
pub(super) fn page_blocks(
    layouter: &mut Layouter,
    store: &TermStore,
    page: TermId,
    layout: Layout,
) -> Result<Blocks, SourceError> {
    let display =
        InterleavedPage::display(store, page).map_err(|error| failed(RunStage::Page)(&error))?;
    Blocks::of(layouter, store, display, layout).map_err(|error| failed(RunStage::Page)(&error))
}

#[cfg(test)]
mod tests {
    use lambda_diagram::Style;
    use lambda_emulate::run::pages::printable_interleaved;
    use lambda_library::Encoding;
    use lambda_library::components::display::interleaved::{Cycles, InterleavedPageState};

    use super::*;

    #[test]
    fn a_display_s_blocks_hold_its_pixels_densities_and_show_them_lit_as_its_bits_are() {
        let terminal = printable_interleaved(Shape { columns: 2, rows: 1 }, Cycles::ONE).unwrap();
        let page = InterleavedPageState::empty(&terminal).appended(&terminal, b"a!").unwrap();
        let mut store = TermStore::new();
        let term = InterleavedPage::encode(&page, &mut store).term();
        let layout = terminal.layout();
        let mut layouter = Layouter::new(Style::Standard);
        let blocks = page_blocks(&mut layouter, &store, term, layout).unwrap();
        // A block a pixel, a cycle's side each.
        assert_eq!(blocks.shape, layout.shape());
        assert_eq!(blocks.side, layout.cycle_side().0);
        let bits = page.bits();
        assert!(bits.bits().iter().any(|&bit| bit) && bits.bits().iter().any(|&bit| !bit));
        for (level, &bit) in blocks.levels.iter().zip(bits.bits()) {
            // Every block holds exactly its pixel's count, and the film
            // shows an unlit pixel's at three eighths and a lit one's at
            // five eighths.
            let density = layout.block_density(bit);
            assert_eq!(
                (level.lit, level.area),
                (u128::from(density.lit), u128::from(density.area)),
                "{bit}"
            );
            assert_eq!(level.calibrated(), if bit { 0.625 } else { 0.375 });
            assert_eq!(level.full(), if bit { 1.0 } else { 0.0 });
            assert_eq!(level.is_lit(), bit);
        }
        // Between and beyond them, the brightness goes on in proportion,
        // and stops at black and at white.
        let level = |lit| BlockLevel { lit, area: 100, off: 40, on: 60 };
        let shown: Vec<f64> =
            [0, 30, 40, 50, 60, 90, 100].map(|lit| level(lit).calibrated()).to_vec();
        assert_eq!(shown, [0.0, 0.25, 0.375, 0.5, 0.625, 1.0, 1.0]);
        // At full contrast, black up to an unlit pixel's count and white
        // from a lit one's.
        let full: Vec<f64> = [0, 30, 40, 50, 60, 90, 100].map(|lit| level(lit).full()).to_vec();
        assert_eq!(full, [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]);
        assert_eq!(blocks.size(), {
            let grid = layout.display_dimensions();
            (f64::from(grid.width.get()), f64::from(grid.height.get()))
        });
        // The whole diagram's blocks hold the grid's, in their places, and
        // those around it, which cover the diagram and are cut to it.
        let grid: Vec<BlockLevel> = blocks
            .boxes()
            .filter_map(|(place, _, level)| match place {
                BlockPlace::Grid(index) => Some((index, level)),
                BlockPlace::Below | BlockPlace::Around => None,
            })
            .enumerate()
            .map(|(order, (index, level))| {
                assert_eq!(order, index);
                level
            })
            .collect();
        assert_eq!(grid, blocks.levels);
        assert!(blocks.diagram.len() > blocks.levels.len());
        let (left, top, right, bottom) = blocks.bounds;
        let dimensions = layout.dimensions();
        assert_eq!(right - left, f64::from(dimensions.width.get()));
        assert_eq!(bottom - top, f64::from(dimensions.height.get()));
        let area: f64 = blocks.boxes().map(|(_, (l, t, r, b), _)| (r - l) * (b - t)).sum();
        assert_eq!(area, (right - left) * (bottom - top));
        // Above the grid, the line of its binder alone: far fainter than
        // an unlit pixel, so shown black; and every block is above the
        // grid or right of it, on it or below it.
        let (place, _, first) = blocks.boxes().next().unwrap();
        assert_eq!(place, BlockPlace::Around);
        assert_eq!((first.calibrated(), first.full()), (0.0, 0.0));
        let count = |wanted: fn(BlockPlace) -> bool| {
            blocks.boxes().filter(|&(place, _, _)| wanted(place)).count()
        };
        let whole = blocks.whole;
        let below = (whole.rows - blocks.above - blocks.shape.rows) * blocks.shape.columns;
        assert_eq!(count(|place| place == BlockPlace::Below), below as usize);
        let around = blocks.above * whole.columns
            + (whole.rows - blocks.above) * (whole.columns - blocks.shape.columns);
        assert_eq!(count(|place| place == BlockPlace::Around), around as usize);
    }

    #[test]
    fn a_display_of_several_cycles_a_pixel_has_as_many_blocks_a_side_each_its_pixel_s() {
        let cycles = Cycles::new(2).unwrap();
        let terminal = printable_interleaved(Shape { columns: 2, rows: 1 }, cycles).unwrap();
        let page = InterleavedPageState::empty(&terminal).appended(&terminal, b"a!").unwrap();
        let mut store = TermStore::new();
        let term = InterleavedPage::encode(&page, &mut store).term();
        let layout = terminal.layout();
        let mut layouter = Layouter::new(Style::Standard);
        let blocks = page_blocks(&mut layouter, &store, term, layout).unwrap();
        // Blocks of a cycle's side, two of them across a pixel and two
        // down, the grid as large as the display's.
        let shape = layout.shape();
        assert_eq!(blocks.side, layout.cycle_side().0);
        assert_eq!(blocks.shape, Shape { columns: 2 * shape.columns, rows: 2 * shape.rows });
        assert_eq!(blocks.size(), {
            let grid = layout.display_dimensions();
            (f64::from(grid.width.get()), f64::from(grid.height.get()))
        });
        // Each holds exactly its pixel's count.
        let bits = page.bits();
        let columns = blocks.shape.columns as usize;
        for (index, level) in blocks.levels.iter().enumerate() {
            let (column, row) = (index % columns, index / columns);
            let bit = bits.bits()[row / 2 * shape.columns as usize + column / 2];
            let density = layout.block_density(bit);
            assert_eq!((level.lit, level.area), (density.lit.into(), density.area.into()));
            assert_eq!(level.is_lit(), bit);
        }
    }
}
