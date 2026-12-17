//! Gradients: shades in equal steps, along one parameter.

use std::fmt;

use super::shade::Shade;
use super::size::PixelSize;

/// The shades of one size lit in equal steps of `1 / 2·unit`, a pixel's
/// pitch cut into `units` units of `unit = P / units` slots, the stripes
/// across the pixel, each `e e`, dark slots `f`, lined slots `c` and a bar
/// `b`.
///
/// A unit with `j` slots lined lights `8 + 4j` pixels of a band's `8·unit`:
/// `(2 + j) / 2·unit`. Lining none to all `unit − 3` of a unit's slots gives
/// every step from two to `unit − 1`. The first step is a unit twice as
/// long with none lined, which a pixel has when it has an even number of
/// units: its mark falls half in each half of the long unit, `e e` in
/// the first and the bar in the second, four pixels a band each, so that
/// boxes as wide as a unit are lit alike there too. The texture repeats
/// every unit, across the border between two pixels as well, so a field of
/// one level is one texture and looks the same however it is cut.
///
/// The more units, the finer the stripes and the fewer the levels. Every
/// number of units that divides the pitch, up to a third of it, makes a
/// gradient, and its levels look even in boxes as wide as a unit, `4P /
/// units` pixels, or any multiple: such a box holds whole units wherever
/// it lies. A narrower box falls between the marks, and the stripes show.
/// So four units a pixel give finer steps but stripes at an eighth of a
/// cell, and sixteen are even to a sixteenth but have few levels; [`DEFAULT`](Self::DEFAULT), the ladder a display is drawn in,
/// is size 8 with eight units of ten slots: nine levels, lit from one twentieth to nine in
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
    units: u32,
}

/// A gradient that a size cannot draw.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GradientError {
    /// No units: a pixel's border is one mark already.
    NoUnits,
    /// More units than the pitch holds: a unit has at least its mark, two
    /// stems and a bar.
    TooManyUnits {
        /// The units asked for.
        units: u32,
        /// The most the pitch holds.
        most: u32,
    },
    /// A number of units that does not divide the pitch, so that the units
    /// would not all be as long and the texture would not repeat across the
    /// border between two pixels.
    UnitsDoNotDivide {
        /// The units asked for.
        units: u32,
        /// The pitch of the size.
        pitch: u32,
    },
}

impl fmt::Display for GradientError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NoUnits => write!(formatter, "a gradient has at least one unit a pixel"),
            Self::TooManyUnits { units, most } => {
                write!(formatter, "{units} units a pixel were asked for; the pitch holds {most}")
            }
            Self::UnitsDoNotDivide { units, pitch } => {
                write!(formatter, "{units} units a pixel do not divide the pitch of {pitch}")
            }
        }
    }
}

impl std::error::Error for GradientError {}

impl Gradient {
    /// The ladder a display is drawn in: size 8, eight units a pixel of ten
    /// slots each, nine levels.
    pub const DEFAULT: Self = match PixelSize::new(8) {
        Ok(size) => Self { size, units: 8 },
        Err(_) => panic!("8 is a pixel size"),
    };

    /// The gradient of `size` with `units` units a pixel: the stripes
    /// across it, each `P / units` slots.
    ///
    /// # Errors
    ///
    /// Fails if there are no units, more than a third of the pitch, or a
    /// number that does not divide it.
    pub const fn new(size: PixelSize, units: u32) -> Result<Self, GradientError> {
        let pitch = size.pitch().0;
        if units == 0 {
            return Err(GradientError::NoUnits);
        }
        if units > pitch / 3 {
            return Err(GradientError::TooManyUnits { units, most: pitch / 3 });
        }
        if !pitch.is_multiple_of(units) {
            return Err(GradientError::UnitsDoNotDivide { units, pitch });
        }
        Ok(Self { size, units })
    }

    /// The size the gradient is drawn at.
    #[must_use]
    pub const fn size(self) -> PixelSize {
        self.size
    }

    /// The units a pixel: the stripes across it.
    #[must_use]
    pub const fn units(self) -> u32 {
        self.units
    }

    /// The slots of a unit, `P / units`.
    #[must_use]
    pub const fn unit(self) -> u32 {
        self.size.pitch().0 / self.units
    }

    /// The first step the gradient has: one twice-long unit's worth if a
    /// pixel has an even number of units, two otherwise.
    const fn first_step(self) -> u32 {
        if self.units.is_multiple_of(2) { 1 } else { 2 }
    }

    /// The levels: the steps from the first to `unit − 1`.
    #[must_use]
    pub const fn levels(self) -> u32 {
        self.unit() - self.first_step()
    }

    /// The shade of `level`, darkest first, if there is such a level: lit
    /// `n / 2·unit` of its texture, `n` the level's step.
    #[must_use]
    pub fn shade(self, level: u32) -> Option<Shade> {
        if level >= self.levels() {
            return None;
        }
        let marks = self.units;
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
        write!(formatter, "{}, {} units of {} slots", self.size, self.units, self.unit())
    }
}
