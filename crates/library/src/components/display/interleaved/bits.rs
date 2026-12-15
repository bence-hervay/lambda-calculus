//! The native value of an interleaved display: a bit for every pixel.

use std::fmt;

use super::super::grid::Position;
use super::layout::Layout;

/// The pixels of an interleaved display of a [`Layout`], each on or off.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Bits {
    layout: Layout,
    bits: Vec<bool>,
}

/// Bits that make no display.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BitsError {
    /// Not one bit for every pixel.
    Length {
        /// The pixels of the layout.
        expected: u64,
        /// The bits given.
        found: u64,
    },
    /// A position off the display.
    OutOfBounds {
        /// The position asked for.
        position: Position,
        /// The display's layout.
        layout: Layout,
    },
}

impl fmt::Display for BitsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Length { expected, found } => {
                write!(formatter, "{found} bits were given for {expected} pixels")
            }
            Self::OutOfBounds { position, layout } => {
                write!(formatter, "{position} is off a display of {}", layout.shape())
            }
        }
    }
}

impl std::error::Error for BitsError {}

/// The rows `top..bottom` of a column, lit, with the rows just above and
/// below them unlit or off the display.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LitRun {
    /// The first lit row, from the top, from zero.
    pub top: u32,
    /// The row after the last lit one.
    pub bottom: u32,
}

impl Bits {
    /// The display of `bits`, row by row from the top, each from the left.
    ///
    /// # Errors
    ///
    /// Fails if there is not one bit for every pixel of the layout.
    pub fn new(layout: Layout, bits: Vec<bool>) -> Result<Self, BitsError> {
        let expected = layout.shape().pixels();
        if bits.len() as u64 != expected {
            return Err(BitsError::Length { expected, found: bits.len() as u64 });
        }
        Ok(Self { layout, bits })
    }

    /// The display with every pixel off.
    #[must_use]
    pub fn off(layout: Layout) -> Self {
        let pixels = usize::try_from(layout.shape().pixels()).expect("a layout's pixels fit");
        Self { layout, bits: vec![false; pixels] }
    }

    /// The layout.
    #[must_use]
    pub const fn layout(&self) -> Layout {
        self.layout
    }

    /// The bits, row by row from the top, each from the left.
    #[must_use]
    pub fn bits(&self) -> &[bool] {
        &self.bits
    }

    /// The bit at `position`.
    ///
    /// # Panics
    ///
    /// Panics if `position` is off the display.
    #[must_use]
    pub fn get(&self, position: Position) -> bool {
        self.bits[self.index(position).expect("a position on the display")]
    }

    /// Sets the bit at `position`.
    ///
    /// # Errors
    ///
    /// Fails, changing nothing, if `position` is off the display.
    pub fn set(&mut self, position: Position, bit: bool) -> Result<(), BitsError> {
        let index =
            self.index(position).ok_or(BitsError::OutOfBounds { position, layout: self.layout })?;
        self.bits[index] = bit;
        Ok(())
    }

    /// The runs of lit pixels of `column`, from the top. There are at most
    /// [`Layout::intervals`] of them.
    ///
    /// # Panics
    ///
    /// Panics if the display has no such column.
    #[must_use]
    pub fn lit_runs(&self, column: u32) -> Vec<LitRun> {
        let shape = self.layout.shape();
        assert!(column < shape.columns, "column {column} is off a display of {shape}");
        let mut runs = Vec::new();
        let mut top = None;
        for row in 0..=shape.rows {
            let lit = row < shape.rows && self.get(Position { column, row });
            match (lit, top) {
                (true, None) => top = Some(row),
                (false, Some(start)) => {
                    runs.push(LitRun { top: start, bottom: row });
                    top = None;
                }
                _ => {}
            }
        }
        runs
    }

    fn index(&self, position: Position) -> Option<usize> {
        let shape = self.layout.shape();
        shape.contains(position).then(|| {
            usize::try_from(u64::from(position.row) * u64::from(shape.columns))
                .expect("a layout's pixels fit")
                + position.column as usize
        })
    }
}
