//! What the one-shot entry point can be told.

use super::rendering::Rendering;
use crate::diagram::Style;
use crate::export::PictureFormat;

/// How [`render_with`](crate::render_with) makes the picture of a term and
/// writes it.
///
/// There is no default: a picture has to be in some format.
/// [`of`](Self::of) gives the defaults for a format.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RenderOptions {
    /// The style of the picture.
    pub style: Style,
    /// The format, with its options and its limit.
    pub rendering: Rendering,
}

impl RenderOptions {
    /// The standard style and `format` with the defaults of its options,
    /// within its default limit.
    #[must_use]
    pub const fn of(format: PictureFormat) -> Self {
        Self { style: Style::Standard, rendering: Rendering::of(format) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_defaults_are_the_standard_style_and_the_defaults_of_the_format() {
        for format in PictureFormat::ALL {
            let options = RenderOptions::of(format);
            assert_eq!(options.style, Style::default());
            assert_eq!(options.rendering, Rendering::of(format));
            assert_eq!(options.rendering.format(), format);
        }
    }
}
