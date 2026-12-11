//! Pixels within a packed row.
//!
//! A row is a slice of bytes. The pixel in column `c` is bit `7 − c mod 8` of
//! byte `c / 8`: the leftmost pixel of a byte is its most significant bit.

/// The bit of the pixel in `column` within the byte that holds it.
pub(crate) const fn mask(column: usize) -> u8 {
    0x80 >> (column % 8)
}

/// Whether the pixel in `column` of a packed row is lit.
pub(crate) const fn is_lit(row: &[u8], column: usize) -> bool {
    row[column / 8] & mask(column) != 0
}

/// Lights the pixels in the columns `start..end` of a packed row.
pub(crate) fn fill(row: &mut [u8], start: usize, end: usize) {
    if start >= end {
        return;
    }
    let (first, last) = (start / 8, (end - 1) / 8);
    let from_start = 0xFF_u8 >> (start % 8);
    let up_to_end = 0xFF_u8 << (7 - (end - 1) % 8);
    if first == last {
        row[first] |= from_start & up_to_end;
    } else {
        row[first] |= from_start;
        row[first + 1..last].fill(0xFF);
        row[last] |= up_to_end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_leftmost_pixel_is_the_most_significant_bit() {
        assert_eq!(mask(0), 0b1000_0000);
        assert_eq!(mask(7), 0b0000_0001);
        assert_eq!(mask(8), 0b1000_0000);
        assert_eq!(mask(13), 0b0000_0100);
    }

    #[test]
    fn filling_lights_exactly_the_requested_columns() {
        for start in 0..40 {
            for end in 0..=40 {
                let mut row = [0_u8; 5];
                fill(&mut row, start, end);
                for column in 0..40 {
                    let expected = (start..end).contains(&column);
                    assert_eq!(is_lit(&row, column), expected, "{start}..{end} at {column}");
                }
            }
        }
    }

    #[test]
    fn filling_keeps_what_was_already_lit() {
        let mut row = [0b1000_0001_u8, 0b0001_0000];
        fill(&mut row, 6, 10);
        assert_eq!(row, [0b1000_0011, 0b1101_0000]);
    }
}
