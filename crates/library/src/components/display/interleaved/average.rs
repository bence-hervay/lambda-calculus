//! The diagram of a display averaged over square blocks, and the blocks
//! shown at a fixed contrast.
//!
//! The diagram is the display at its own scale, black and white; its
//! pixels differ only in density, by `1/T`. Averaged over blocks of side
//! `k`, from a row that puts a block's edge on the grid's top, every block
//! inside a logical pixel at `k = T` holds exactly `K₀` or `K₁` lit
//! pixels. [`Layout::averaging`] is the frame of those blocks for
//! [`Layouter::frame_coverage`](lambda_diagram::Layouter::frame_coverage),
//! which counts them on the term as a graph, and [`Layout::brightness`]
//! shows a count with `K₀` at three eighths and `K₁` at five eighths, the
//! same for every display, so that a display that changes keeps its
//! contrast.

use std::fmt;
use std::num::NonZeroU32;

use lambda_diagram::{
    Bands, Coverage, Dimensions, Frame, Height, Lead, Position, ScaleRatio, Skip, Width,
};

use super::layout::Layout;

/// The side of the blocks a diagram is averaged over, `k`, in pixels of
/// the diagram, at least one.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct BlockSide(NonZeroU32);

impl BlockSide {
    /// Blocks of `pixels` a side, or `None` for zero.
    #[must_use]
    pub const fn new(pixels: u32) -> Option<Self> {
        match NonZeroU32::new(pixels) {
            Some(pixels) => Some(Self(pixels)),
            None => None,
        }
    }

    /// The side in pixels.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

impl fmt::Display for BlockSide {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{0} × {0} blocks", self.0)
    }
}

/// The brightness [`Layout::brightness`] shows an unlit block with.
pub const OFF_BRIGHTNESS: f64 = 0.375;

/// The brightness [`Layout::brightness`] shows a lit block with.
pub const ON_BRIGHTNESS: f64 = 0.625;

impl Layout {
    /// The side at which every block inside a logical pixel holds exactly
    /// its pixel's count: a cycle's, `T`.
    #[must_use]
    pub const fn calibration_side(self) -> BlockSide {
        BlockSide(NonZeroU32::new(self.cycle_side().0).expect("a cycle has columns"))
    }

    /// The frame that averages the diagram over blocks of `side`, each
    /// output pixel one block: the blocks start at the left edge and at
    /// row `2 − k⌈2/k⌉`, so that one starts on the grid's top row and the
    /// line of `d`'s binder is in the blocks above it; whatever they hold
    /// beyond the diagram is unlit; and they cover the whole diagram.
    #[must_use]
    pub fn averaging(self, side: BlockSide) -> Frame {
        let k = side.get();
        let top = self.display_origin().row.get();
        let lead = u64::from(k * top.div_ceil(k) - top);
        let diagram = self.dimensions();
        let rows = (u64::from(diagram.height.get()) + lead).div_ceil(u64::from(k));
        let scale = ScaleRatio::new(1, u64::from(k)).expect("a block has pixels");
        Frame {
            dimensions: Dimensions::new(
                Width::new(diagram.width.get().div_ceil(k)),
                Height::new(u32::try_from(rows).expect("a block is at least a pixel")),
            ),
            horizontal: scale,
            vertical: scale,
            origin: Position::ORIGIN,
            bands: Bands::ONE,
            lead: Lead { columns: 0, rows: lead },
            skip: Skip::NONE,
        }
    }

    /// How bright to show a block whose lit pixels are `coverage`: `K₀`
    /// of a block of side `T` at [`OFF_BRIGHTNESS`] and `K₁` at
    /// [`ON_BRIGHTNESS`], and every other density in proportion,
    /// `3/8 + (ρ − ρ₀)/(ρ₁ − ρ₀)/4`, clipped to `[0, 1]`. The ends are
    /// fixed, so a display keeps its contrast however many of its pixels
    /// are on, all or none included.
    #[must_use]
    pub fn brightness(self, coverage: Coverage) -> f64 {
        // `(ρ − ρ₀)/(ρ₁ − ρ₀) = (lit·T − (3Q + 1)·area) / area`, exact
        // wherever the products are below 2⁵³.
        #[expect(clippy::cast_precision_loss, reason = "a brightness to show")]
        let (lit, area) = (coverage.lit() as f64, coverage.area() as f64);
        let side = f64::from(self.cycle_side().0);
        #[expect(clippy::cast_precision_loss, reason = "a brightness to show")]
        let off = (self.block_density(false).lit / u64::from(self.cycle_side().0)) as f64;
        let steps = (lit * side - off * area) / area;
        (OFF_BRIGHTNESS + steps * (ON_BRIGHTNESS - OFF_BRIGHTNESS)).clamp(0.0, 1.0)
    }
}
