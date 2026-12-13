//! How an exact coverage becomes one of 256 greys.

use lambda_term::option::named_option;

/// How the exact coverage of an output pixel becomes a [`Grey`].
///
/// A coverage is a fraction `lit / area`. Both rules take the nearest of
/// the 256 greys `0/255 … 255/255` to it, a tie going to the lighter one:
/// the grey `⌊(510 · lit + area) / (2 · area)⌋`. They differ only for a
/// coverage below half of `1/255`, which the nearest grey makes 0:
///
/// | rounding  | a pixel with something lit, but less than 1/510 of it |
/// |-----------|-------------------------------------------------------|
/// | `visible` | grey 1: a lone thin line never vanishes from a frame  |
/// | `nearest` | grey 0: every pixel the nearest grey, no exception    |
///
/// So with `visible` a pixel is background exactly when nothing of the
/// picture is lit in it, whatever the scale; the price is that the faintest
/// pixels are a little too bright. Under both rules a pixel is 255 when at
/// least 509/510 of it is lit.
///
/// [`Grey`]: crate::Grey
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Rounding {
    /// The nearest grey, but never 0 for a pixel with anything lit in it.
    #[default]
    Visible,
    /// The nearest grey.
    Nearest,
}

named_option! {
    Rounding: "rounding" {
        Visible => "visible",
        Nearest => "nearest",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_roundings_have_names_and_visible_is_the_default() {
        assert_eq!(Rounding::NAMES, ["visible", "nearest"]);
        assert_eq!(Rounding::default(), Rounding::Visible);
        assert_eq!("nearest".parse(), Ok(Rounding::Nearest));
    }
}
