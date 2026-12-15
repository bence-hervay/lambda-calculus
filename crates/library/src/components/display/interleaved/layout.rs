//! The layout of an interleaved display: its form, its shape, its cycles,
//! and every measure that follows from them.

use std::fmt;

use lambda_diagram::{Column, Dimensions, Height, Position, Row, Width};
use lambda_term::option::named_option;

use super::super::grid::Shape;
use super::super::pixel::Density;

/// The two terms of a display, the same rods in the same places.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Form {
    /// The term as designed: each pair is one rod applied to the other,
    /// and the tree of pairs is applied to a tree of identities. Every pair
    /// is a redex, so this is a picture and not a value: a reduction that
    /// reaches it takes it apart.
    Picture,
    /// A normal form: the whole display is `λd. …`, each pair is the long
    /// rod and the short one given to `d`, and the tree of pairs is applied
    /// to a tree of `d`s. Each pair has the wire of its `d` beside its rods,
    /// from the top to below the display, which makes the pair twelve
    /// columns wide and both densities a little different.
    Value,
}

named_option! {
    Form: "form" {
        Picture => "picture",
        Value => "value",
    }
}

impl Form {
    /// The columns of one pair, with the blank column after it.
    #[must_use]
    pub const fn pair_width(self) -> NativeSide {
        match self {
            Self::Picture => NativeSide(8),
            Self::Value => NativeSide(12),
        }
    }

    /// The rows of the diagram above the display: the line of `d`'s binder
    /// and the row under it.
    #[must_use]
    pub const fn rows_above(self) -> u32 {
        match self {
            Self::Picture => 0,
            Self::Value => 2,
        }
    }

    /// The pixels one pair lights in two rows of the display, `v` of whose
    /// pairs, at most one, are on: the rods' lines on one row, and their
    /// wires and that of `d`.
    const fn lit_per_two_rows(self, on: u32) -> u32 {
        match self {
            Self::Picture => 6 + 2 * on,
            Self::Value => 8 + 2 * on,
        }
    }
}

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

/// The number of pairs in one cycle, `Q = ⌈H/2⌉`: the most separate runs
/// of lit pixels a column of `H` pixels can have.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Intervals(pub u32);

/// A length in the pixels of the diagram, the same across and down: the
/// side of a logical pixel, `D`, or of a cycle, `T`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct NativeSide(pub u32);

/// The number of pairs of rods in the whole display, `N = W·Q·S`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct PairCount(pub u64);

/// The number of binders of a long rod, `L = H·D/2 + σ`: every long rod
/// reaches below the logical display.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct RodHeight(pub u32);

/// The number of leaves of the tree the pairs are applied to: `G`
/// identities in a picture, `G + 1` variables `d` in a value.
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

/// The form, shape and cycles of an interleaved display, `W`, `H` and
/// `S`, and every measure of its term and its diagram, all of which fit
/// the coordinates of a diagram.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Layout {
    form: Form,
    shape: Shape,
    cycles: Cycles,
}

impl Layout {
    /// The layout of a display in `form` of `shape` with `cycles` across
    /// a pixel.
    ///
    /// # Errors
    ///
    /// Fails if the shape has no pixels, or if the diagram would be wider
    /// or higher than [`u32::MAX`] pixels.
    pub fn new(form: Form, shape: Shape, cycles: Cycles) -> Result<Self, LayoutError> {
        if shape.pixels() == 0 {
            return Err(LayoutError::Empty(shape));
        }
        let intervals = u128::from(shape.rows.div_ceil(2));
        let side = intervals * u128::from(form.pair_width().0) * u128::from(cycles.0);
        let pairs = u128::from(shape.columns) * intervals * u128::from(cycles.0);
        let leaves = u128::from(padding(form, levels(pairs)));
        let margin = 4 * leaves - 1;
        for (axis, count) in [(Axis::Across, shape.columns), (Axis::Down, shape.rows)] {
            let pixels = u128::from(count) * side + margin;
            if pixels > u128::from(u32::MAX) {
                let pixels = u64::try_from(pixels).unwrap_or(u64::MAX);
                return Err(LayoutError::TooLarge { axis, pixels });
            }
        }
        Ok(Self { form, shape, cycles })
    }

    /// The form of the term.
    #[must_use]
    pub const fn form(self) -> Form {
        self.form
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

    /// The pairs in one cycle, `Q = ⌈H/2⌉`.
    #[must_use]
    pub const fn intervals(self) -> Intervals {
        Intervals(self.shape.rows.div_ceil(2))
    }

    /// The side of a cycle, `T`, eight or twelve columns a pair, and of
    /// the squares whose density is exactly their pixel's wherever they
    /// lie inside it.
    #[must_use]
    pub const fn cycle_side(self) -> NativeSide {
        NativeSide(self.form.pair_width().0 * self.intervals().0)
    }

    /// The side of a logical pixel, `D = T·S`.
    #[must_use]
    pub const fn pixel_side(self) -> NativeSide {
        NativeSide(self.cycle_side().0 * self.cycles.0)
    }

    /// The pairs of the whole display, `N = W·Q·S`.
    #[must_use]
    pub const fn pairs(self) -> PairCount {
        PairCount(self.shape.columns as u64 * self.intervals().0 as u64 * self.cycles.0 as u64)
    }

    /// The binders of a long rod, `L = H·D/2 + σ`.
    #[must_use]
    pub const fn rod_height(self) -> RodHeight {
        let levels = levels(self.pairs().0 as u128);
        RodHeight(self.shape.rows * self.pixel_side().0 / 2 + sigma(levels))
    }

    /// The leaves of the tree the pairs are applied to.
    #[must_use]
    pub const fn padding(self) -> Padding {
        Padding(padding(self.form, levels(self.pairs().0 as u128)))
    }

    /// Where the logical display begins in the diagram: the top left
    /// corner, below the line of `d`'s binder in a value.
    #[must_use]
    pub const fn display_origin(self) -> Position {
        Position::new(Column::new(0), Row::new(self.form.rows_above()))
    }

    /// The logical display, `W·D` by `H·D` pixels.
    #[must_use]
    pub const fn display_dimensions(self) -> Dimensions {
        let side = self.pixel_side().0;
        Dimensions::new(Width::new(self.shape.columns * side), Height::new(self.shape.rows * side))
    }

    /// What the diagram has beyond the display across and down, `δ`: four
    /// columns a leaf of the padding, but the last, `4G − 1` for a
    /// picture and `4G + 3` for a value, whose two rows above the display
    /// are part of it.
    #[must_use]
    pub const fn margin(self) -> NativeSide {
        NativeSide(4 * self.padding().0 - 1)
    }

    /// The whole diagram, `(W·D + δ) × (H·D + δ)`.
    #[must_use]
    pub const fn dimensions(self) -> Dimensions {
        let (display, margin) = (self.display_dimensions(), self.margin().0);
        Dimensions::new(
            Width::new(display.width.get() + margin),
            Height::new(display.height.get() + margin),
        )
    }

    /// The pixels a square of a cycle's side lights wherever it lies inside
    /// a logical pixel that is on or off, of all it has: `24Q² + 8Qv` of
    /// `64Q²` for a picture, `48Q² + 12Qv` of `144Q²` for a value.
    #[must_use]
    pub const fn block_density(self, on: bool) -> Density {
        let (side, q) = (self.cycle_side().0 as u64, self.intervals().0 as u64);
        // A block is T/2 pairs of rows; every pair of rows holds Q pairs.
        let lit =
            side / 2 * q * self.form.lit_per_two_rows(0) as u64 + if on { side / 2 * 2 } else { 0 };
        Density { lit, area: side * side }
    }

    /// The pixels a logical pixel lights, of all it has: `3D²/8 + vSD` of
    /// `D²` for a picture, `D²/3 + vSD` for a value.
    #[must_use]
    pub const fn pixel_density(self, on: bool) -> Density {
        let (side, cycles) = (self.pixel_side().0 as u64, self.cycles.0 as u64);
        let pairs = self.intervals().0 as u64 * cycles;
        let lit = side / 2 * pairs * self.form.lit_per_two_rows(0) as u64
            + if on { side / 2 * 2 * cycles } else { 0 };
        Density { lit, area: side * side }
    }

    /// The brightness a picture is shown with where its density, averaged
    /// over about a cycle's side, is `density`: the off density stays, the
    /// on density goes up to five eighths, and everything between and
    /// beyond is moved in proportion,
    /// `b = 3/8 + (ρ − ρ_off) / (ρ_on − ρ_off) / 4`.
    /// For a picture, whose off density is three eighths, this is
    /// `b = 3/8 + 2Q(ρ − 3/8)`.
    #[must_use]
    pub fn brightness(self, density: f64) -> f64 {
        let (off, on) = (self.block_density(false).ratio(), self.block_density(true).ratio());
        0.375 + (density - off) / (on - off) / 4.0
    }
}

impl fmt::Display for Layout {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "a {} of {} pixels, {}", self.form, self.shape, self.cycles)
    }
}

/// The levels of a balanced tree of `pairs` leaves, `ℓ = ⌈log₂ N⌉`.
const fn levels(pairs: u128) -> u32 {
    if pairs <= 1 { 0 } else { u128::BITS - (pairs - 1).leading_zeros() }
}

/// `σ = 1 + (ℓ mod 2)`, which makes `ℓ + σ` odd.
const fn sigma(levels: u32) -> u32 {
    1 + levels % 2
}

/// The leaves of the padding: `G = (ℓ + σ + 3)/2`, and one more for a
/// value, whose diagram is then as much wider as it is higher.
const fn padding(form: Form, levels: u32) -> u32 {
    let identities = (levels + sigma(levels) + 3) / 2;
    match form {
        Form::Picture => identities,
        Form::Value => identities + 1,
    }
}
