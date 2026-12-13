//! The native value of a display: a shade for every pixel.

use std::fmt;

use super::super::pixel::{PixelSize, Shade};

/// The width and height of a display, in pixels.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Shape {
    /// Pixels in a row.
    pub columns: u32,
    /// Rows.
    pub rows: u32,
}

impl Shape {
    /// The pixels of the display.
    #[must_use]
    pub const fn pixels(self) -> u64 {
        self.columns as u64 * self.rows as u64
    }

    /// Whether `position` is on the display.
    #[must_use]
    pub const fn contains(self, position: Position) -> bool {
        position.column < self.columns && position.row < self.rows
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} × {}", self.columns, self.rows)
    }
}

/// A pixel's place: its column from the left and its row from the top.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Position {
    /// From the left, from zero.
    pub column: u32,
    /// From the top, from zero.
    pub row: u32,
}

impl fmt::Display for Position {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "({}, {})", self.column, self.row)
    }
}

/// A shade for every pixel of a [`Shape`], all of one [`PixelSize`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Canvas {
    shape: Shape,
    shades: Vec<Shade>,
}

/// A canvas that cannot be made.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CanvasError {
    /// A display with no pixels.
    Empty(Shape),
    /// Not one shade for every pixel.
    Length {
        /// The pixels of the shape.
        expected: u64,
        /// The shades given.
        found: u64,
    },
    /// A pixel of another size than the first.
    MixedSizes {
        /// Where.
        position: Position,
        /// The size of the first pixel.
        expected: PixelSize,
        /// The size of this one.
        found: PixelSize,
    },
    /// A position off the display.
    OutOfBounds {
        /// The position asked for.
        position: Position,
        /// The display's shape.
        shape: Shape,
    },
}

impl fmt::Display for CanvasError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Empty(shape) => write!(formatter, "a display of {shape} has no pixels"),
            Self::Length { expected, found } => {
                write!(formatter, "{found} shades were given for {expected} pixels")
            }
            Self::MixedSizes { position, expected, found } => write!(
                formatter,
                "the pixel at {position} has size {found}; the display's are {expected}"
            ),
            Self::OutOfBounds { position, shape } => {
                write!(formatter, "{position} is off a display of {shape}")
            }
        }
    }
}

impl std::error::Error for CanvasError {}

impl Canvas {
    /// The canvas of `shades`, row by row from the top, each from the left.
    ///
    /// # Errors
    ///
    /// Fails if the shape has no pixels, if there is not one shade for
    /// each, or if they are not all of one size.
    pub fn new(shape: Shape, shades: Vec<Shade>) -> Result<Self, CanvasError> {
        if shape.pixels() == 0 {
            return Err(CanvasError::Empty(shape));
        }
        if shades.len() as u64 != shape.pixels() {
            return Err(CanvasError::Length {
                expected: shape.pixels(),
                found: shades.len() as u64,
            });
        }
        let expected = shades[0].size();
        if let Some(index) = shades.iter().position(|shade| shade.size() != expected) {
            let found = shades[index].size();
            let position = Self::position(shape, index);
            return Err(CanvasError::MixedSizes { position, expected, found });
        }
        Ok(Self { shape, shades })
    }

    /// The canvas of `shape` with every pixel `shade`.
    ///
    /// # Errors
    ///
    /// Fails if the shape has no pixels.
    pub fn filled(shape: Shape, shade: Shade) -> Result<Self, CanvasError> {
        let pixels = usize::try_from(shape.pixels()).unwrap_or(usize::MAX);
        Self::new(shape, vec![shade; pixels])
    }

    /// The display's shape.
    #[must_use]
    pub const fn shape(&self) -> Shape {
        self.shape
    }

    /// The size of every pixel.
    #[must_use]
    pub fn size(&self) -> PixelSize {
        self.shades[0].size()
    }

    /// The shades, row by row from the top, each from the left.
    #[must_use]
    pub fn shades(&self) -> &[Shade] {
        &self.shades
    }

    /// The shade at `position`.
    ///
    /// # Panics
    ///
    /// If `position` is off the display.
    #[must_use]
    pub fn shade(&self, position: Position) -> Shade {
        assert!(self.shape.contains(position), "{position} is off a display of {}", self.shape);
        self.shades[self.index(position)]
    }

    /// Sets the pixel at `position` to `shade`.
    ///
    /// # Errors
    ///
    /// Fails if `position` is off the display or `shade` is of another size.
    pub fn set(&mut self, position: Position, shade: Shade) -> Result<(), CanvasError> {
        if !self.shape.contains(position) {
            return Err(CanvasError::OutOfBounds { position, shape: self.shape });
        }
        if shade.size() != self.size() {
            return Err(CanvasError::MixedSizes {
                position,
                expected: self.size(),
                found: shade.size(),
            });
        }
        let index = self.index(position);
        self.shades[index] = shade;
        Ok(())
    }

    fn index(&self, position: Position) -> usize {
        position.row as usize * self.shape.columns as usize + position.column as usize
    }

    fn position(shape: Shape, index: usize) -> Position {
        let columns = shape.columns as usize;
        #[expect(clippy::cast_possible_truncation, reason = "within the shape")]
        let position = Position { column: (index % columns) as u32, row: (index / columns) as u32 };
        position
    }
}
