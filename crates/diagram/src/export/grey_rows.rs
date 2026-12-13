//! The rows of a greymap as a file wants them.
//!
//! The formats of greys, PGM and eight-bit PNG, both store a pixel as one
//! byte that says how white it is, 0 black and 255 white, row after row
//! from the top. A [`Greymap`] stores how much of each pixel is lit, so
//! with white lines its bytes are the rows as they stand, and with black
//! lines every byte is turned around, a block of rows at a time: the
//! memory an export needs besides the greymap is at most one block.

use std::io;

use super::polarity::{Polarity, Shade};
use super::rows::BLOCK_BYTES;
use crate::greymap::Greymap;

/// Hands every row of `greymap`, as bytes that say how white each pixel
/// is when the lines are as `polarity` says, to `sink`: whole rows at a
/// time, in order.
///
/// # Errors
///
/// Fails if `sink` does, and with [`io::ErrorKind::OutOfMemory`] if there
/// is no memory for one block of rows.
pub(super) fn for_each_block(
    greymap: &Greymap,
    polarity: Polarity,
    mut sink: impl FnMut(&[u8]) -> io::Result<()>,
) -> io::Result<()> {
    let bytes = greymap.as_bytes();
    if bytes.is_empty() {
        return Ok(());
    }
    match polarity.lines() {
        Shade::White => sink(bytes),
        Shade::Black => {
            let width = greymap.dimensions().width.get() as usize;
            let block_bytes = (BLOCK_BYTES / width).max(1) * width;
            let mut block = Vec::new();
            block.try_reserve_exact(block_bytes.min(bytes.len())).map_err(|_| {
                let message = format!(
                    "there is no memory for one row of a picture of {} pixels",
                    greymap.dimensions()
                );
                io::Error::new(io::ErrorKind::OutOfMemory, message)
            })?;
            for rows in bytes.chunks(block_bytes) {
                block.clear();
                block.extend(rows.iter().map(|&level| u8::MAX - level));
                sink(&block)?;
            }
            Ok(())
        }
    }
}
