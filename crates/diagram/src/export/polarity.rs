//! Which of the two colours the lines get.

use lambda_term::option::named_option;

/// One of the two colours of a picture.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Shade {
    /// Pure black.
    Black,
    /// Pure white.
    White,
}

/// Which of the two colours the lines get.
///
/// A [`Bitmap`](crate::Bitmap) only knows which pixels are lit. The formats
/// that have colours take a polarity that says what lit means.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Polarity {
    /// White lines on a black background.
    #[default]
    LightOnDark,
    /// Black lines on a white background.
    DarkOnLight,
}

named_option! {
    Polarity: "polarity" {
        LightOnDark => "light-on-dark",
        DarkOnLight => "dark-on-light",
    }
}

impl Polarity {
    /// The colour of the lines: of the lit pixels.
    #[must_use]
    pub const fn lines(self) -> Shade {
        match self {
            Self::LightOnDark => Shade::White,
            Self::DarkOnLight => Shade::Black,
        }
    }

    /// The colour of the background: of the pixels that are not lit.
    #[must_use]
    pub const fn background(self) -> Shade {
        self.lines().opposite()
    }
}

impl Shade {
    /// The other colour.
    #[must_use]
    pub const fn opposite(self) -> Self {
        match self {
            Self::Black => Self::White,
            Self::White => Self::Black,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_lines_on_black_are_the_default() {
        assert_eq!(Polarity::default(), Polarity::LightOnDark);
        assert_eq!(Polarity::LightOnDark.lines(), Shade::White);
        assert_eq!(Polarity::LightOnDark.background(), Shade::Black);
        assert_eq!(Polarity::DarkOnLight.lines(), Shade::Black);
        assert_eq!(Polarity::DarkOnLight.background(), Shade::White);
    }

    #[test]
    fn the_polarities_have_names() {
        assert_eq!(Polarity::ALL, [Polarity::LightOnDark, Polarity::DarkOnLight]);
        assert_eq!(Polarity::NAMES, ["light-on-dark", "dark-on-light"]);
        assert_eq!("dark-on-light".parse(), Ok(Polarity::DarkOnLight));
        assert_eq!(
            "sepia".parse::<Polarity>().unwrap_err().to_string(),
            "unknown polarity \"sepia\": expected light-on-dark or dark-on-light"
        );
    }
}
