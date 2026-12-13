//! What every export of a picture can be told.

use super::polarity::Polarity;
use crate::geometry::Scale;

/// How a picture is written to a file.
///
/// The defaults are what the pictures of lambda diagrams usually look like:
/// pure white lines on a pure black background, every pixel of the diagram
/// one pixel of the file.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ExportOptions {
    /// Which of the two colours the lines get.
    pub polarity: Polarity,
    /// How many times larger the picture is written across and down:
    /// every pixel becomes a rectangle of that many pixels. The raster
    /// formats enlarge the
    /// picture while they write it and never hold more than one enlarged
    /// row in memory.
    pub scale: Scale,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_is_white_on_black_at_the_original_size() {
        let options = ExportOptions::default();
        assert_eq!((options.polarity, options.scale), (Polarity::LightOnDark, Scale::ONE));
    }
}
