//! Gradients: shades in equal steps, along one parameter.

use std::fmt;

use super::shade::Shade;
use super::size::PixelSize;

/// The shades of one size whose pitch is cut into units of `unit` slots,
/// each `e e`, dark slots `f`, lined slots `c` and a bar `b`: level `j`
/// lines `j` slots of every unit, from none to all `unit − 3` of them.
///
/// A unit of level `j` lights `8 + 4j` pixels of a band's `8·unit`, so the
/// texture of level `j` is `(2 + j) / 2·unit` lit, and the levels go up in
/// equal steps of `1 / 2·unit`. The texture repeats every unit, across the
/// border between two pixels too, so a field of one level is one texture
/// and looks the same however it is cut.
///
/// [`DEFAULT`](Self::DEFAULT), the ladder a display is drawn in, is size 8
/// with units of ten slots: eight levels, lit from a tenth to nine
/// twentieths in steps of a twentieth: the lowest size at which such a
/// gradient looks even, its pixels 315 pixels a side.
///
/// ```
/// use lambda_library::components::display::pixel::Gradient;
///
/// let gradient = Gradient::DEFAULT;
/// assert_eq!(gradient.levels(), 8);
/// let shades = gradient.shades();
/// assert_eq!(shades[3].to_string(), "eeffffcccb".repeat(8));
/// // Level 3 of units of ten: five lit pixels of twenty.
/// let texture = shades[3].texture();
/// assert_eq!(20 * texture.lit, 5 * texture.area);
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Gradient {
    size: PixelSize,
    unit: u32,
}

/// A gradient that a size cannot draw.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GradientError {
    /// A unit shorter than its mark: two stems and a bar.
    UnitTooShort {
        /// The unit asked for.
        unit: u32,
    },
    /// A unit that does not divide the pitch, so that the texture would not
    /// repeat across the border between two pixels.
    UnitDoesNotDivide {
        /// The unit asked for.
        unit: u32,
        /// The pitch of the size.
        pitch: u32,
    },
}

impl fmt::Display for GradientError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnitTooShort { unit } => {
                write!(formatter, "a unit of {unit} slots was asked for; a unit has at least 3")
            }
            Self::UnitDoesNotDivide { unit, pitch } => {
                write!(formatter, "a unit of {unit} slots does not divide the pitch of {pitch}")
            }
        }
    }
}

impl std::error::Error for GradientError {}

impl Gradient {
    /// The ladder a display is drawn in: size 8, units of ten slots, eight
    /// levels.
    pub const DEFAULT: Self = match PixelSize::new(8) {
        Ok(size) => Self { size, unit: 10 },
        Err(_) => panic!("8 is a pixel size"),
    };

    /// The gradient of `size` in units of `unit` slots.
    ///
    /// # Errors
    ///
    /// Fails if the unit is shorter than three slots or does not divide the
    /// pitch.
    pub const fn new(size: PixelSize, unit: u32) -> Result<Self, GradientError> {
        let pitch = size.pitch().0;
        if unit < 3 {
            return Err(GradientError::UnitTooShort { unit });
        }
        if pitch % unit != 0 {
            return Err(GradientError::UnitDoesNotDivide { unit, pitch });
        }
        Ok(Self { size, unit })
    }

    /// The size the gradient is drawn at.
    #[must_use]
    pub const fn size(self) -> PixelSize {
        self.size
    }

    /// The slots of a unit.
    #[must_use]
    pub const fn unit(self) -> u32 {
        self.unit
    }

    /// The levels, `unit − 2`: from no slot of a unit lined to all.
    #[must_use]
    pub const fn levels(self) -> u32 {
        self.unit - 2
    }

    /// The shade of `level`, darkest first, if there is such a level.
    #[must_use]
    pub fn shade(self, level: u32) -> Option<Shade> {
        let marks = self.size.pitch().0 / self.unit;
        (level < self.levels()).then(|| {
            Shade::new(self.size, marks, marks * level, 0)
                .expect("a level lines at most the free slots of every unit")
        })
    }

    /// Every shade of the gradient, darkest first.
    #[must_use]
    pub fn shades(self) -> Vec<Shade> {
        (0..self.levels()).filter_map(|level| self.shade(level)).collect()
    }
}

impl fmt::Display for Gradient {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}, units of {} slots", self.size, self.unit)
    }
}
