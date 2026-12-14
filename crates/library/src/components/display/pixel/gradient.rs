//! Gradients: shades in equal steps, along one parameter.

use std::fmt;

use super::shade::Shade;
use super::size::PixelSize;

/// The shades of one size lit in equal steps of `1 / 2·unit`, the pitch cut
/// into units of `unit` slots, each `e e`, dark slots `f`, lined slots `c`
/// and a bar `b`.
///
/// A unit with `j` slots lined lights `8 + 4j` pixels of a band's `8·unit`:
/// `(2 + j) / 2·unit`. Lining none to all `unit − 3` of a unit's slots gives
/// every step from two to `unit − 1`. The first step is a unit twice as
/// long with none lined, which a pitch holds when it holds an even number
/// of units: its mark falls half in each half of the long unit, `e e` in
/// the first and the bar in the second, four pixels a band each, so that
/// boxes as wide as a unit are lit alike there too. The texture repeats
/// every unit, across the border between two pixels as well, so a field of
/// one level is one texture and looks the same however it is cut.
///
/// [`DEFAULT`](Self::DEFAULT), the ladder a display is drawn in, is size 8
/// with units of ten slots: nine levels, lit from one twentieth to nine in
/// steps of a twentieth: the lowest size at which such a gradient looks
/// even, its pixels 315 pixels a side.
///
/// ```
/// use lambda_library::components::display::pixel::Gradient;
///
/// let gradient = Gradient::DEFAULT;
/// assert_eq!(gradient.levels(), 9);
/// let shades = gradient.shades();
/// assert_eq!(shades[0].to_string(), format!("ee{}b", "f".repeat(17)).repeat(4));
/// assert_eq!(shades[4].to_string(), "eeffffcccb".repeat(8));
/// // Level 4: five lit pixels of twenty.
/// let texture = shades[4].texture();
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
    /// The ladder a display is drawn in: size 8, units of ten slots, nine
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

    /// The first step the gradient has: one twice-long unit's worth if the
    /// pitch holds an even number of units, two otherwise.
    const fn first_step(self) -> u32 {
        if (self.size.pitch().0 / self.unit) % 2 == 0 { 1 } else { 2 }
    }

    /// The levels: the steps from the first to `unit − 1`.
    #[must_use]
    pub const fn levels(self) -> u32 {
        self.unit - self.first_step()
    }

    /// The shade of `level`, darkest first, if there is such a level: lit
    /// `n / 2·unit` of its texture, `n` the level's step.
    #[must_use]
    pub fn shade(self, level: u32) -> Option<Shade> {
        if level >= self.levels() {
            return None;
        }
        let marks = self.size.pitch().0 / self.unit;
        let step = self.first_step() + level;
        let shade = if step == 1 {
            Shade::new(self.size, marks / 2, 0, 0)
        } else {
            Shade::new(self.size, marks, marks * (step - 2), 0)
        };
        Some(shade.expect("a step lines at most the free slots of every unit"))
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
