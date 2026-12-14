//! Text in unscii-8, the font the library's displays write in.

use lambda_library::components::display::text::GlyphSet;

use super::Canvas;
use crate::colour::Rgb;

/// Writes text on a canvas in unscii-8, each pixel of a glyph a square of
/// pixels.
#[derive(Clone, Debug)]
pub struct TextWriter {
    font: GlyphSet,
    width: u32,
    height: u32,
}

impl TextWriter {
    /// A writer in unscii-8.
    #[must_use]
    pub fn unscii_8() -> Self {
        let font = GlyphSet::unscii_8();
        let size = font.drawn('M').size();
        Self { width: size.width(), height: size.height(), font }
    }

    /// The width of `text` written at `scale`, in pixels.
    #[must_use]
    pub fn width(&self, text: &str, scale: u32) -> i64 {
        i64::try_from(text.chars().count()).unwrap_or(i64::MAX / 2) * i64::from(self.width * scale)
    }

    /// The height of a line written at `scale`, in pixels.
    #[must_use]
    pub const fn height(&self, scale: u32) -> i64 {
        (self.height * scale) as i64
    }

    /// Writes `text` with its top left corner at `(left, top)`, each pixel
    /// of a glyph `scale` pixels a side, in `colour`, `amount` of it over
    /// what is there, on a shadow of the background a pixel of the font
    /// down and to the right.
    #[allow(clippy::too_many_arguments)]
    pub fn write(
        &self,
        canvas: &mut Canvas,
        text: &str,
        (left, top): (i64, i64),
        scale: u32,
        colour: Rgb,
        shadow: Rgb,
        amount: f32,
    ) {
        let side = i64::from(scale.max(1));
        for (offset, ink) in [(side, shadow), (0, colour)] {
            let mut x = left + offset;
            for character in text.chars() {
                let glyph = self.font.drawn(character);
                for (column, row) in glyph.lit() {
                    let (column, row) = (i64::from(column), i64::from(row));
                    let corner = (x + column * side, top + offset + row * side);
                    canvas.blend_rectangle(corner, (corner.0 + side, corner.1 + side), ink, amount);
                }
                x += i64::from(self.width) * side;
            }
        }
    }
}
