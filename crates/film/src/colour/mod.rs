//! Colours: linear light for mixing, sRGB for the file, and hues at full
//! saturation and value for the marks.

use std::fmt;

/// A colour in linear light, each channel from 0 to 1. Colours are mixed
/// and averaged in linear light, and turned into sRGB only for the file.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Rgb {
    /// Red.
    pub red: f32,
    /// Green.
    pub green: f32,
    /// Blue.
    pub blue: f32,
}

impl Rgb {
    /// Black.
    pub const BLACK: Self = Self { red: 0.0, green: 0.0, blue: 0.0 };
    /// White.
    pub const WHITE: Self = Self { red: 1.0, green: 1.0, blue: 1.0 };

    /// The colour whose sRGB channels are `red`, `green` and `blue`.
    #[must_use]
    pub fn from_srgb8(red: u8, green: u8, blue: u8) -> Self {
        Self {
            red: srgb_to_linear(f32::from(red) / 255.0),
            green: srgb_to_linear(f32::from(green) / 255.0),
            blue: srgb_to_linear(f32::from(blue) / 255.0),
        }
    }

    /// The grey that looks `level` of the way from black to white, `level`
    /// from 0 to 1 in sRGB.
    #[must_use]
    pub fn grey(level: f32) -> Self {
        let linear = srgb_to_linear(level.clamp(0.0, 1.0));
        Self { red: linear, green: linear, blue: linear }
    }

    /// The colour of `hue` at full saturation and full value.
    #[must_use]
    pub fn of_hue(hue: Hue) -> Self {
        // HSV with S = V = 1: one channel at 1, one at 0, one on a ramp.
        let sector = hue.get() / 60.0;
        let ramp = 1.0 - (sector % 2.0 - 1.0).abs();
        let (red, green, blue) = match sector as u32 {
            0 => (1.0, ramp, 0.0),
            1 => (ramp, 1.0, 0.0),
            2 => (0.0, 1.0, ramp),
            3 => (0.0, ramp, 1.0),
            4 => (ramp, 0.0, 1.0),
            _ => (1.0, 0.0, ramp),
        };
        Self { red: srgb_to_linear(red), green: srgb_to_linear(green), blue: srgb_to_linear(blue) }
    }

    /// Every channel times `factor`.
    #[must_use]
    pub fn scaled(self, factor: f32) -> Self {
        Self { red: self.red * factor, green: self.green * factor, blue: self.blue * factor }
    }

    /// The colour `amount` of the way from this one to `other`.
    #[must_use]
    pub fn mixed(self, other: Self, amount: f32) -> Self {
        let keep = 1.0 - amount;
        Self {
            red: self.red * keep + other.red * amount,
            green: self.green * keep + other.green * amount,
            blue: self.blue * keep + other.blue * amount,
        }
    }

    /// The channels in sRGB, eight bits each.
    #[must_use]
    pub fn to_srgb8(self) -> [u8; 3] {
        [linear_to_srgb8(self.red), linear_to_srgb8(self.green), linear_to_srgb8(self.blue)]
    }
}

/// A hue in degrees, from 0 (red) through 120 (green) and 240 (blue),
/// below 360.
#[derive(Clone, Copy, PartialEq, PartialOrd, Debug)]
pub struct Hue(f32);

impl Hue {
    /// The hue of `degrees`, or `None` unless it is from 0 to below 360.
    #[must_use]
    pub fn new(degrees: f32) -> Option<Self> {
        (degrees.is_finite() && (0.0..360.0).contains(&degrees)).then_some(Self(degrees))
    }

    /// The degrees.
    #[must_use]
    pub const fn get(self) -> f32 {
        self.0
    }
}

impl fmt::Display for Hue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}°", self.0)
    }
}

/// The sRGB transfer curve, from encoded to linear.
#[must_use]
pub fn srgb_to_linear(encoded: f32) -> f32 {
    if encoded <= 0.040_45 { encoded / 12.92 } else { ((encoded + 0.055) / 1.055).powf(2.4) }
}

/// The sRGB transfer curve, from linear to encoded in eight bits, rounded
/// to the nearest; a value outside 0 to 1 is taken as the nearer end.
#[must_use]
pub fn linear_to_srgb8(linear: f32) -> u8 {
    let linear = if linear.is_nan() { 0.0 } else { linear.clamp(0.0, 1.0) };
    let encoded =
        if linear <= 0.003_130_8 { linear * 12.92 } else { 1.055 * linear.powf(1.0 / 2.4) - 0.055 };
    // In 0..=1 after the clamp, so the product is in 0..=255.
    (encoded * 255.0 + 0.5) as u8
}

/// A table from linear light to sRGB in eight bits, for a whole frame:
/// 4,096 linear levels, each the encoding of its middle.
#[derive(Clone, Debug)]
pub struct SrgbTable {
    levels: Vec<u8>,
}

impl SrgbTable {
    const LEVELS: usize = 4096;

    /// The table.
    #[must_use]
    pub fn new() -> Self {
        let levels = (0..Self::LEVELS)
            .map(|level| linear_to_srgb8((level as f32 + 0.5) / Self::LEVELS as f32))
            .collect();
        Self { levels }
    }

    /// The sRGB byte of `linear`, to within one level of the curve.
    #[must_use]
    pub fn encode(&self, linear: f32) -> u8 {
        let level = (linear.clamp(0.0, 1.0) * Self::LEVELS as f32) as usize;
        self.levels[level.min(Self::LEVELS - 1)]
    }
}

impl Default for SrgbTable {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_hues_are_the_primaries_and_secondaries() {
        let channels = |degrees: f32| Rgb::of_hue(Hue::new(degrees).unwrap()).to_srgb8();
        assert_eq!(channels(0.0), [255, 0, 0]);
        assert_eq!(channels(60.0), [255, 255, 0]);
        assert_eq!(channels(120.0), [0, 255, 0]);
        assert_eq!(channels(180.0), [0, 255, 255]);
        assert_eq!(channels(240.0), [0, 0, 255]);
        assert_eq!(channels(300.0), [255, 0, 255]);
        assert_eq!(channels(30.0), [255, 128, 0]);
    }

    #[test]
    fn hues_outside_a_turn_are_refused() {
        assert_eq!(Hue::new(360.0), None);
        assert_eq!(Hue::new(-1.0), None);
        assert_eq!(Hue::new(f32::NAN), None);
    }

    #[test]
    fn the_srgb_curve_goes_there_and_back() {
        for byte in 0..=255u8 {
            let linear = srgb_to_linear(f32::from(byte) / 255.0);
            assert_eq!(linear_to_srgb8(linear), byte);
        }
        let table = SrgbTable::new();
        for byte in [0u8, 1, 17, 128, 254, 255] {
            let linear = srgb_to_linear(f32::from(byte) / 255.0);
            assert!(table.encode(linear).abs_diff(byte) <= 1, "{byte}");
        }
    }
}
