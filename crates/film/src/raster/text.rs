//! Text in unscii-8, the font the library's displays write in.

use lambda_library::components::display::text::GlyphSet;

use super::{Accumulator, Canvas};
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

    /// The width of a character written `scale` pixels a pixel of the
    /// font, in pixels.
    #[must_use]
    pub fn advance(&self, scale: f64) -> f64 {
        f64::from(self.width) * scale
    }

    /// The height of a line written `scale` pixels a pixel of the font, in
    /// pixels.
    #[must_use]
    pub fn line_height(&self, scale: f64) -> f64 {
        f64::from(self.height) * scale
    }

    /// Writes `parts`, each text in its colour, one after another, with
    /// the top left corner at `(left, top)`, each pixel of a glyph a
    /// square `scale` pixels a side, anywhere and of any size, `amount` of
    /// it over what is there. The glyphs are drawn into `scratch` first,
    /// each pixel the area of them it holds, so that their edges are
    /// smooth as they move and grow.
    pub fn write_scaled(
        &self,
        (canvas, scratch): (&mut Canvas, &mut Accumulator),
        parts: &[(&str, Rgb)],
        (left, top): (f64, f64),
        scale: f64,
        amount: f32,
    ) {
        let characters: usize = parts.iter().map(|(text, _)| text.chars().count()).sum();
        if amount <= 0.0 || scale <= 0.0 || characters == 0 {
            return;
        }
        let (corner_left, corner_top) = (left.floor(), top.floor());
        let (offset_left, offset_top) = (left - corner_left, top - corner_top);
        let width = (offset_left + self.advance(scale) * characters as f64).ceil() + 1.0;
        let height = (offset_top + self.line_height(scale)).ceil() + 1.0;
        let size = canvas.size();
        // Only so much of it as could be on the canvas.
        if width > f64::from(size.width) * 4.0 || height > f64::from(size.height) * 4.0 {
            return;
        }
        scratch.reset(width as u32, height as u32);
        let mut x = offset_left;
        for &(text, colour) in parts {
            for character in text.chars() {
                let glyph = self.font.drawn(character);
                for (column, row) in glyph.lit() {
                    let from = (x + f64::from(column) * scale, offset_top + f64::from(row) * scale);
                    scratch.add_rectangle(from, (from.0 + scale, from.1 + scale), colour, 1.0);
                }
                x += self.advance(scale);
            }
        }
        canvas.compose(scratch, (corner_left as i64, corner_top as i64), amount);
    }
}
