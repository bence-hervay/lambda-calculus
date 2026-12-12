//! The *Up* filter: every row as its difference from the row above.
//!
//! In a PNG file each row of the picture becomes a scanline: one byte that
//! names a filter type, then the bytes of the row as that filter leaves
//! them. The Up filter, type 2, takes from every byte the byte above it,
//! modulo 256; above the first row there are zeros.
//!
//! [`UpFilter`] takes rows in blocks, as [`Rows`](crate::export::rows)
//! hands them on, and hands scanlines on in blocks of its own: whole
//! scanlines, up to [`BLOCK_BYTES`] at once unless a single scanline is
//! longer. The compressor is paid by the call, so a picture of two million
//! rows of one byte must not become two million calls.

use std::io;
use std::num::NonZeroUsize;

use crate::export::rows::BLOCK_BYTES;

/// The filter type byte of the Up filter.
const UP: u8 = 2;

/// The scanlines of a picture, from its rows.
pub(super) struct UpFilter {
    /// The bytes of one row.
    row_bytes: usize,
    /// The size of a full block of scanlines.
    block_bytes: usize,
    /// The row above the next one: zeros before the first.
    above: Vec<u8>,
    /// Scanlines collected for the next block.
    scanlines: Vec<u8>,
}

impl UpFilter {
    /// A filter for rows of `row_bytes` each.
    ///
    /// # Errors
    ///
    /// Fails with [`io::ErrorKind::OutOfMemory`] if there is no memory for
    /// one row and one block of scanlines.
    pub(super) fn new(row_bytes: NonZeroUsize) -> io::Result<Self> {
        let row_bytes = row_bytes.get();
        let out_of_memory = || {
            let message = format!(
                "there is no memory to filter the rows of a picture of {row_bytes} bytes a row"
            );
            io::Error::new(io::ErrorKind::OutOfMemory, message)
        };
        let scanline_bytes = row_bytes.checked_add(1).ok_or_else(out_of_memory)?;
        let block_bytes = (BLOCK_BYTES / scanline_bytes).max(1) * scanline_bytes;
        let mut above = Vec::new();
        above.try_reserve_exact(row_bytes).map_err(|_| out_of_memory())?;
        above.resize(row_bytes, 0);
        let mut scanlines = Vec::new();
        scanlines.try_reserve_exact(block_bytes).map_err(|_| out_of_memory())?;
        Ok(Self { row_bytes, block_bytes, above, scanlines })
    }

    /// Filters `rows`, a whole number of rows that follow the ones
    /// filtered before, and hands every block of scanlines that fills up to
    /// `sink`.
    pub(super) fn filter(
        &mut self,
        rows: &[u8],
        mut sink: impl FnMut(&[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        debug_assert_eq!(rows.len() % self.row_bytes, 0, "a whole number of rows");
        let mut last: Option<&[u8]> = None;
        for row in rows.chunks_exact(self.row_bytes) {
            if self.scanlines.len() == self.block_bytes {
                sink(&self.scanlines)?;
                self.scanlines.clear();
            }
            let above = last.unwrap_or(&self.above);
            self.scanlines.push(UP);
            self.scanlines
                .extend(row.iter().zip(above).map(|(&here, &above)| here.wrapping_sub(above)));
            last = Some(row);
        }
        if let Some(last) = last {
            self.above.copy_from_slice(last);
        }
        Ok(())
    }

    /// Hands the scanlines that are left to `sink`.
    pub(super) fn finish(self, mut sink: impl FnMut(&[u8]) -> io::Result<()>) -> io::Result<()> {
        if self.scanlines.is_empty() { Ok(()) } else { sink(&self.scanlines) }
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn filter_of(row_bytes: usize) -> UpFilter {
        UpFilter::new(NonZeroUsize::new(row_bytes).expect("a row of at least a byte")).unwrap()
    }

    /// The blocks of scanlines a filter hands on for rows that arrive in
    /// the given pieces.
    fn blocks(row_bytes: usize, pieces: &[&[u8]]) -> Vec<Vec<u8>> {
        let mut blocks = Vec::new();
        let mut filter = filter_of(row_bytes);
        let mut keep = |block: &[u8]| {
            blocks.push(block.to_vec());
            Ok(())
        };
        for piece in pieces {
            filter.filter(piece, &mut keep).unwrap();
        }
        filter.finish(&mut keep).unwrap();
        blocks
    }

    /// Undoes the filter, as a decoder does: every scanline must say Up.
    fn unfiltered(scanlines: &[u8], row_bytes: usize) -> Vec<u8> {
        let mut rows: Vec<u8> = Vec::new();
        for scanline in scanlines.chunks(row_bytes + 1) {
            assert_eq!(scanline.len(), row_bytes + 1, "a whole scanline");
            assert_eq!(scanline[0], 2, "the filter type");
            for &difference in &scanline[1..] {
                let above = rows.len().checked_sub(row_bytes).map_or(0, |above| rows[above]);
                rows.push(difference.wrapping_add(above));
            }
        }
        rows
    }

    #[test]
    fn a_scanline_is_the_filter_type_and_the_differences_from_the_row_above() {
        let rows = [[0xE0, 0x01], [0x40, 0x01], [0x40, 0xFF], [0x41, 0x00]].concat();
        let expected = [
            [2, 0xE0, 0x01], // above the first row there are zeros
            [2, 0x60, 0x00], // 0x40 − 0xE0, modulo 256
            [2, 0x00, 0xFE],
            [2, 0x01, 0x01], // 0x00 − 0xFF, modulo 256
        ]
        .concat();
        assert_eq!(blocks(2, &[&rows]), [expected]);
    }

    #[test]
    fn the_row_above_is_remembered_from_one_piece_to_the_next() {
        let rows = [[0x10, 0x20], [0x11, 0x22], [0x13, 0x26], [0x17, 0x2E]].concat();
        let whole = blocks(2, &[&rows]);
        assert_eq!(blocks(2, &[&rows[..2], &rows[2..4], &rows[4..6], &rows[6..]]), whole);
        assert_eq!(blocks(2, &[&rows[..4], &[], &rows[4..]]), whole);
        assert_eq!(blocks(2, &[&rows[..6], &rows[6..]]), whole);
    }

    #[test]
    fn short_scanlines_leave_in_blocks_and_long_ones_one_at_a_time() {
        let sizes = |row_bytes: usize, rows: usize| -> Vec<usize> {
            let rows = vec![0x55; row_bytes * rows];
            blocks(row_bytes, &[&rows]).iter().map(Vec::len).collect()
        };
        // A tower: a hundred thousand rows of one byte are four blocks.
        assert_eq!(sizes(1, 100_000), [65_536, 65_536, 65_536, 3_392]);
        // Scanlines of three bytes: a block is a whole number of them.
        assert_eq!(sizes(2, 30_000), [65_535, 24_465]);
        // A block is full only when the next scanline does not fit.
        assert_eq!(sizes(32_767, 2), [65_536]);
        assert_eq!(sizes(32_768, 2), [32_769, 32_769]);
        assert_eq!(sizes(70_000, 3), [70_001; 3]);
        assert_eq!(sizes(5, 0), [0_usize; 0]);
    }

    #[test]
    fn a_row_there_is_no_memory_for_is_an_error() {
        for row_bytes in [usize::MAX, usize::MAX / 2] {
            let Err(error) = UpFilter::new(NonZeroUsize::new(row_bytes).unwrap()) else {
                panic!("a row of {row_bytes} bytes was allocated");
            };
            assert_eq!(error.kind(), io::ErrorKind::OutOfMemory);
            assert_eq!(
                error.to_string(),
                format!(
                    "there is no memory to filter the rows of a picture of {row_bytes} bytes a row"
                )
            );
        }
    }

    #[test]
    fn a_sink_that_fails_stops_the_filter() {
        let rows = vec![0xAA; 70_000];
        let mut filter = filter_of(1);
        let mut calls = 0;
        let error = filter
            .filter(&rows, |_| {
                calls += 1;
                Err(io::Error::from(io::ErrorKind::StorageFull))
            })
            .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::StorageFull);
        assert_eq!(calls, 1);
    }

    proptest! {
        #[test]
        fn unfiltering_gives_back_the_rows_however_they_arrive(
            row_bytes in 1_usize..40,
            bytes in proptest::collection::vec(any::<u8>(), 0..600),
            cuts in proptest::collection::vec(0_usize..16, 0..8),
        ) {
            let rows = &bytes[..bytes.len() / row_bytes * row_bytes];
            let mut pieces = Vec::new();
            let mut rest = rows;
            for cut in cuts {
                let (piece, after) = rest.split_at((cut * row_bytes).min(rest.len()));
                pieces.push(piece);
                rest = after;
            }
            pieces.push(rest);
            let scanlines = blocks(row_bytes, &pieces).concat();
            prop_assert_eq!(scanlines.len(), rows.len() + rows.len() / row_bytes);
            prop_assert_eq!(unfiltered(&scanlines, row_bytes), rows);
        }
    }
}
