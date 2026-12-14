//! Fonts: the bitmaps of characters, for drawing text on a display.
//!
//! [`UNSCII_8`] is the 8 × 8 font of unscii 2.1 by viznut, in the Public
//! Domain, as the file `corpus/external/unscii-2.1/unscii-8.hex` in the
//! `.hex` format of GNU Unifont, a glyph a line, `CODEPOINT:BITMAP`; the
//! `README.md` there records where it came from and its checksum. It is
//! read by `lambda_library::components::display::text::read_hex`.

/// unscii-8: 3,191 glyphs eight pixels high, in the `.hex` format.
pub const UNSCII_8: &str = include_str!("../../../../corpus/external/unscii-2.1/unscii-8.hex");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unscii_8_has_a_glyph_a_line_of_eight_rows() {
        let lines: Vec<&str> = UNSCII_8.lines().collect();
        assert_eq!(lines.len(), 3191);
        let narrow = lines
            .iter()
            .filter(|line| line.split_once(':').is_some_and(|(_, bitmap)| bitmap.len() == 16));
        assert_eq!(narrow.count(), 3190, "every glyph but U+0000 is 8 wide");
        assert!(lines.contains(&"00041:183C66667E666600"));
    }
}
