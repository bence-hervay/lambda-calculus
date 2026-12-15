//! The layout of an interleaved display: its shape, its cycles, and every
//! measure that follows from them.

use std::fmt;

use lambda_diagram::{Column, Dimensions, Height, Position, Rectangle, Row, Width};

use super::super::grid::{self, Shape};
use super::super::pixel::Density;

/// The rows of the diagram above the grid: the line of `d`'s binder and the
/// row under it.
const ROWS_ABOVE: u32 = 2;

/// The number of interleave cycles across a logical pixel, `S`, at least
/// one. More cycles make the pixels larger and their texture finer, at the
/// same two densities.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Cycles(u32);

impl Cycles {
    /// One cycle: the smallest pixels.
    pub const ONE: Self = Self(1);

    /// `count` cycles.
    ///
    /// # Errors
    ///
    /// Fails with [`LayoutError::NoCycles`] if `count` is zero.
    pub const fn new(count: u32) -> Result<Self, LayoutError> {
        if count == 0 { Err(LayoutError::NoCycles) } else { Ok(Self(count)) }
    }

    /// The number of cycles.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for Cycles {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let plural = if self.0 == 1 { "" } else { "s" };
        write!(formatter, "{} cycle{plural}", self.0)
    }
}

/// The number of slots in one cycle, `Q = ⌈H/2⌉`: the most separate runs
/// of lit pixels a column of `H` pixels can have.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Intervals(pub u32);

/// A length in the pixels of the diagram, the same across and down: the
/// side of a logical pixel, `D`, of a cycle, `T`, or the margin, `δ`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct NativeSide(pub u32);

/// The number of cycles in the whole display, `N = W·S`: the leaves of the
/// balanced tree.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct CycleCount(pub u64);

/// The number of binders of a long rod, `L = H·D/2 + σ`: every long rod
/// reaches below the grid.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct RodHeight(pub u32);

/// The number of `d`s the tree of cycles is applied to, `G`, which make the
/// diagram as much wider than the grid as it is higher.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Padding(pub u32);

/// Which side of a diagram.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Axis {
    /// Across: columns.
    Across,
    /// Down: rows.
    Down,
}

/// A layout that cannot be made.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LayoutError {
    /// No cycles: a pixel would have no width.
    NoCycles,
    /// A shape without pixels.
    Empty(Shape),
    /// A diagram longer along `axis` than the coordinates of a diagram go.
    TooLarge {
        /// The side that is too long.
        axis: Axis,
        /// Its length in pixels, or [`u64::MAX`] if it is longer still.
        pixels: u64,
    },
}

impl fmt::Display for LayoutError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NoCycles => write!(formatter, "a display needs at least one cycle a pixel"),
            Self::Empty(shape) => write!(formatter, "a display of {shape} has no pixels"),
            Self::TooLarge { axis, pixels } => {
                let side = match axis {
                    Axis::Across => "wide",
                    Axis::Down => "high",
                };
                write!(
                    formatter,
                    "the diagram would be {pixels} pixels {side}, more than the {} a diagram \
                     can have",
                    u32::MAX
                )
            }
        }
    }
}

impl std::error::Error for LayoutError {}

/// The shape and cycles of an interleaved display, `W`, `H` and `S`, and
/// every measure of its term and its diagram, all of which fit the
/// coordinates of a diagram.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Layout {
    shape: Shape,
    cycles: Cycles,
}

impl Layout {
    /// The layout of a display of `shape` with `cycles` across a pixel.
    ///
    /// # Errors
    ///
    /// Fails if the shape has no pixels, or if the diagram would be wider
    /// or higher than [`u32::MAX`] pixels.
    pub fn new(shape: Shape, cycles: Cycles) -> Result<Self, LayoutError> {
        if shape.pixels() == 0 {
            return Err(LayoutError::Empty(shape));
        }
        let intervals = shape.rows.div_ceil(2);
        let side = u128::from(cycle_side(intervals)) * u128::from(cycles.0);
        let leaves = u128::from(shape.columns) * u128::from(cycles.0);
        let margin = 4 * u128::from(padding(intervals, levels(leaves))) - 1;
        for (axis, count) in [(Axis::Across, shape.columns), (Axis::Down, shape.rows)] {
            let pixels = u128::from(count) * side + margin;
            if pixels > u128::from(u32::MAX) {
                let pixels = u64::try_from(pixels).unwrap_or(u64::MAX);
                return Err(LayoutError::TooLarge { axis, pixels });
            }
        }
        Ok(Self { shape, cycles })
    }

    /// The width and height in pixels, `W` and `H`.
    #[must_use]
    pub const fn shape(self) -> Shape {
        self.shape
    }

    /// The cycles across a pixel, `S`.
    #[must_use]
    pub const fn cycles(self) -> Cycles {
        self.cycles
    }

    /// The slots of one cycle, `Q = ⌈H/2⌉`.
    #[must_use]
    pub const fn intervals(self) -> Intervals {
        Intervals(self.shape.rows.div_ceil(2))
    }

    /// The side of a cycle, `T = 8Q + 4`: four columns for its `d` and
    /// eight for each slot's two rods, the blank column after each
    /// included. It is also the side of the squares whose density is
    /// exactly their pixel's wherever they lie inside it.
    #[must_use]
    pub const fn cycle_side(self) -> NativeSide {
        NativeSide(cycle_side(self.intervals().0))
    }

    /// The side of a logical pixel, `D = T·S`.
    #[must_use]
    pub const fn pixel_side(self) -> NativeSide {
        NativeSide(self.cycle_side().0 * self.cycles.0)
    }

    /// The cycles of the whole display, `N = W·S`.
    #[must_use]
    pub const fn cycle_count(self) -> CycleCount {
        CycleCount(self.shape.columns as u64 * self.cycles.0 as u64)
    }

    /// The binders of a long rod, `L = H·D/2 + σ`.
    #[must_use]
    pub const fn rod_height(self) -> RodHeight {
        let levels = levels(self.cycle_count().0 as u128);
        RodHeight(self.shape.rows * self.pixel_side().0 / 2 + sigma(levels))
    }

    /// The `d`s the tree of cycles is applied to,
    /// `G = Q + (σ + ℓ + 3)/2`.
    #[must_use]
    pub const fn padding(self) -> Padding {
        Padding(padding(self.intervals().0, levels(self.cycle_count().0 as u128)))
    }

    /// What the diagram has beyond the grid across and down, `δ = 4G − 1`:
    /// across, four columns a `d` of the padding but the last; down, the
    /// line of `d`'s binder above the grid, and below it the long rods'
    /// ends and the links of the cycles and of the tree.
    #[must_use]
    pub const fn margin(self) -> NativeSide {
        NativeSide(4 * self.padding().0 - 1)
    }

    /// Where the grid begins in the diagram: the left edge, two rows down,
    /// below the line of `d`'s binder.
    #[must_use]
    pub const fn display_origin(self) -> Position {
        Position::new(Column::new(0), Row::new(ROWS_ABOVE))
    }

    /// The grid, `W·D` by `H·D` pixels.
    #[must_use]
    pub const fn display_dimensions(self) -> Dimensions {
        let side = self.pixel_side().0;
        Dimensions::new(Width::new(self.shape.columns * side), Height::new(self.shape.rows * side))
    }

    /// The square of the diagram that the logical pixel at `position`
    /// is: `[cD, (c + 1)D) × [2 + rD, 2 + (r + 1)D)`.
    ///
    /// # Panics
    ///
    /// Panics if `position` is off the display.
    #[must_use]
    pub fn cell(self, position: grid::Position) -> Rectangle {
        assert!(self.shape.contains(position), "{position} is off a display of {}", self.shape);
        let side = self.pixel_side().0;
        Rectangle {
            corner: Position::new(
                Column::new(position.column * side),
                Row::new(ROWS_ABOVE + position.row * side),
            ),
            dimensions: Dimensions::new(Width::new(side), Height::new(side)),
        }
    }

    /// The whole diagram, `(W·D + δ) × (H·D + δ)`, whatever the bits.
    #[must_use]
    pub const fn dimensions(self) -> Dimensions {
        let (display, margin) = (self.display_dimensions(), self.margin().0);
        Dimensions::new(
            Width::new(display.width.get() + margin),
            Height::new(display.height.get() + margin),
        )
    }

    /// The pixels a square of a cycle's side lights wherever it lies inside
    /// a logical pixel that is on or off, `K_v = (3Q + 1 + v)·T`, of the
    /// `T²` it has: in two rows a cycle lights six pixels of each slot's
    /// eight columns, two of its `d`'s wire, and two more in the slot of
    /// the run the row is in, if it is in one.
    #[must_use]
    pub const fn block_density(self, on: bool) -> Density {
        let side = self.cycle_side().0 as u64;
        Density { lit: self.lit_per_two_cycle_rows(on) * side, area: side * side }
    }

    /// The pixels a logical pixel lights, `M_v = (3Q + 1 + v)·T·S²`, of
    /// the `D²` it has.
    #[must_use]
    pub const fn pixel_density(self, on: bool) -> Density {
        let (side, cycles) = (self.pixel_side().0 as u64, self.cycles.0 as u64);
        Density { lit: self.block_density(on).lit * cycles * cycles, area: side * side }
    }

    /// `3Q + 1 + v`: half of what a cycle lights in two rows.
    const fn lit_per_two_cycle_rows(self, on: bool) -> u64 {
        3 * self.intervals().0 as u64 + 1 + on as u64
    }
}

impl fmt::Display for Layout {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "an interleaved display of {} pixels, {}", self.shape, self.cycles)
    }
}

/// `T = 8Q + 4`.
const fn cycle_side(intervals: u32) -> u32 {
    8 * intervals + 4
}

/// The levels of a balanced tree of `leaves` leaves, `ℓ = ⌈log₂ N⌉`.
const fn levels(leaves: u128) -> u32 {
    if leaves <= 1 { 0 } else { u128::BITS - (leaves - 1).leading_zeros() }
}

/// `σ = 1 + (ℓ mod 2)`, which makes `ℓ + σ` odd.
const fn sigma(levels: u32) -> u32 {
    1 + levels % 2
}

/// `G = Q + (σ + ℓ + 3)/2`.
const fn padding(intervals: u32, levels: u32) -> u32 {
    intervals + (levels + sigma(levels) + 3) / 2
}
