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

/// The bits of the last byte of a packed row of `width` pixels that are
/// pixels; the others are padding.
pub(crate) const fn used_bits_of_last_byte(width: usize) -> u8 {
    match width % 8 {
        0 => 0xFF,
        used => 0xFF << (8 - used),
    }
}

/// Lights the pixels in the columns `start..end` of a packed row, and
/// returns the number of bytes it wrote to.
///
/// The first and the last byte of the run get a mask each; all the bytes
/// between them are set by one [`fill`](slice::fill), which the compiler
/// turns into the widest stores the machine has.
pub(crate) fn fill(row: &mut [u8], start: usize, end: usize) -> usize {
    if start >= end {
        return 0;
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
    last - first + 1
}

/// Repeats every pixel of a row a fixed number of times.
///
/// A byte of a row becomes exactly `factor` bytes of the widened row. Up to
/// a factor of eight those bytes fit a 64-bit number, and the widener holds
/// the number for each of the 256 bytes there are, so a byte is widened by
/// one lookup and one store. Beyond that every run of lit pixels is one
/// [`fill`].
pub(crate) struct Widener {
    factor: usize,
    /// What each byte becomes: its eight pixels, each repeated `factor`
    /// times, from the most significant bit down. `None` if that is more
    /// than 64 bits.
    patterns: Option<[u64; 256]>,
}

impl Widener {
    /// The largest factor at which a widened byte fits 64 bits.
    const LARGEST_FACTOR_WITH_PATTERNS: usize = 8;

    /// A widener that repeats every pixel `factor` times.
    pub(crate) fn new(factor: usize) -> Self {
        let patterns = (1..=Self::LARGEST_FACTOR_WITH_PATTERNS).contains(&factor).then(|| {
            let mut patterns = [0; 256];
            for (byte, pattern) in (0..=u8::MAX).zip(&mut patterns) {
                *pattern = widened_byte(byte, factor);
            }
            patterns
        });
        Self { factor, patterns }
    }

    /// Lights, in the blank row `target`, the pixels of the first `width`
    /// pixels of `source`, each repeated.
    ///
    /// Dark bytes of the source are skipped, eight at a time where the row
    /// is dark for long, so the cost is the length of the source plus the
    /// bytes of it that are not dark, and beyond a factor of eight the
    /// bytes of the target that end up lit.
    pub(crate) fn widen(&self, source: &[u8], width: usize, target: &mut [u8]) {
        let factor = self.factor;
        let source = &source[..width.div_ceil(8)];
        let Some(last) = source.len().checked_sub(1) else { return };
        for (group, bytes) in source.chunks(8).enumerate() {
            if bytes.iter().all(|&byte| byte == 0) {
                continue;
            }
            for (position, &byte) in (group * 8..).zip(bytes) {
                // Bits past the width are no pixels, whatever they hold.
                let byte =
                    if position == last { byte & used_bits_of_last_byte(width) } else { byte };
                if byte == 0 {
                    continue;
                }
                match &self.patterns {
                    Some(patterns) => {
                        let pattern = patterns[usize::from(byte)].to_be_bytes();
                        let place = &mut target[position * factor..];
                        // All eight bytes are stored where there is room
                        // for them. Those past the first `factor` are dark
                        // and land on bytes that are still blank, to be
                        // written when their own byte of the source comes.
                        match place.first_chunk_mut() {
                            Some(whole) => *whole = pattern,
                            None => place.copy_from_slice(&pattern[..place.len()]),
                        }
                    }
                    None => {
                        let mut rest = byte;
                        while rest != 0 {
                            let start = rest.leading_zeros() as usize;
                            let end = start + (rest << start).leading_ones() as usize;
                            let first = position * 8 + start;
                            fill(target, first * factor, (position * 8 + end) * factor);
                            rest &= 0xFF_u8.checked_shr(end as u32).unwrap_or(0);
                        }
                    }
                }
            }
        }
    }
}

/// The eight pixels of `byte`, each repeated `factor` times, at the top of
/// a 64-bit number: the first pixel in its most significant bits.
///
/// # Panics
///
/// Panics if `factor` is zero or more than eight.
fn widened_byte(byte: u8, factor: usize) -> u64 {
    assert!((1..=8).contains(&factor), "eight pixels at factor {factor} are not 64 bits");
    let run = u64::MAX << (64 - factor);
    let mut widened = 0;
    let mut rest = byte;
    while rest != 0 {
        let pixel = rest.leading_zeros() as usize;
        widened |= run >> (pixel * factor);
        rest &= !(0x80 >> pixel);
    }
    widened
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
    fn the_padding_is_what_the_width_leaves_of_the_last_byte() {
        assert_eq!(used_bits_of_last_byte(8), 0b1111_1111);
        assert_eq!(used_bits_of_last_byte(16), 0b1111_1111);
        assert_eq!(used_bits_of_last_byte(1), 0b1000_0000);
        assert_eq!(used_bits_of_last_byte(11), 0b1110_0000);
        assert_eq!(used_bits_of_last_byte(15), 0b1111_1110);
    }

    #[test]
    fn filling_lights_exactly_the_requested_columns() {
        for start in 0..40 {
            for end in 0..=40 {
                let mut row = [0_u8; 5];
                let written = fill(&mut row, start, end);
                for column in 0..40 {
                    let expected = (start..end).contains(&column);
                    assert_eq!(is_lit(&row, column), expected, "{start}..{end} at {column}");
                }
                let touched = row.iter().filter(|&&byte| byte != 0).count();
                assert_eq!(written, touched, "{start}..{end}");
            }
        }
    }

    #[test]
    fn filling_keeps_what_was_already_lit() {
        let mut row = [0b1000_0001_u8, 0b0001_0000];
        assert_eq!(fill(&mut row, 6, 10), 2);
        assert_eq!(row, [0b1000_0011, 0b1101_0000]);
    }

    #[test]
    fn a_run_writes_one_byte_for_every_eight_pixels_and_at_most_two_more() {
        let mut row = [0_u8; 64];
        for (start, end) in [(0, 1), (7, 9), (3, 300), (8, 16), (1, 512), (0, 512)] {
            let written = fill(&mut row, start, end);
            assert!(written <= (end - start) / 8 + 2, "{start}..{end} wrote {written} bytes");
        }
    }

    #[test]
    fn widening_repeats_every_pixel_in_place() {
        // #..#.... ..#
        let source = [0b1001_0000, 0b0010_0000];
        let mut target = [0_u8; 5];
        Widener::new(3).widen(&source, 11, &mut target);
        let shown: String =
            (0..33).map(|column| if is_lit(&target, column) { '#' } else { '.' }).collect();
        assert_eq!(shown, "###......###..................###");
        // At a factor of one the row is copied.
        let mut copy = [0_u8; 2];
        Widener::new(1).widen(&source, 11, &mut copy);
        assert_eq!(copy, source);
    }

    #[test]
    fn widening_agrees_with_lighting_every_pixel_by_hand() {
        // Runs of every length, alone, at both ends of a byte and across
        // bytes, and a stretch dark for longer than eight bytes.
        let source = [
            0b1011_0111,
            0x00,
            0xFF,
            0b0000_0001,
            0b1000_0000,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0b0101_0101,
            0xFF,
            0b1100_0011,
        ];
        // Every width cuts the row somewhere else, mostly with lit bits
        // behind the cut, which are no pixels. Factors up to eight take the
        // short way, by the patterns, the others the long one.
        for factor in 1..=19 {
            let widener = Widener::new(factor);
            assert_eq!(widener.patterns.is_some(), factor <= 8);
            for width in 0..=source.len() * 8 {
                let mut target = vec![0_u8; (width * factor).div_ceil(8)];
                widener.widen(&source, width, &mut target);
                for column in 0..width * factor {
                    assert_eq!(
                        is_lit(&target, column),
                        is_lit(&source, column / factor),
                        "column {column} of a row {width} wide at factor {factor}"
                    );
                }
                if let Some(&last) = target.last() {
                    let padding = !used_bits_of_last_byte(width * factor);
                    assert_eq!(last & padding, 0, "width {width}, factor {factor}");
                }
            }
        }
    }

    #[test]
    fn a_widened_byte_is_its_pixels_from_the_top_of_sixty_four_bits() {
        assert_eq!(widened_byte(0b1000_0001, 1), 0x8100_0000_0000_0000);
        assert_eq!(widened_byte(0b1000_0001, 2), 0xC003_0000_0000_0000);
        assert_eq!(widened_byte(0b0100_0000, 3), 0x1C00_0000_0000_0000);
        assert_eq!(widened_byte(0b1000_0001, 8), 0xFF00_0000_0000_00FF);
        assert_eq!(widened_byte(0xFF, 8), u64::MAX);
        assert_eq!(widened_byte(0, 5), 0);
    }

    #[test]
    #[should_panic(expected = "eight pixels at factor 9 are not 64 bits")]
    fn a_byte_widened_more_than_eightfold_has_no_pattern() {
        widened_byte(1, 9);
    }
}
