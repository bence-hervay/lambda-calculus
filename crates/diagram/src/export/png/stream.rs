//! The file as it is written: scanlines in, chunks out.
//!
//! [`ImageWriter`] owns the one buffer the file passes through. The
//! signature and the header go into it first. Scanlines are compressed
//! straight into the space after them, as the data of an image-data chunk
//! whose length is filled in when the chunk is closed. When the buffer is
//! full the chunk is closed and the buffer written, in one piece, and the
//! next chunk begins at its start. The end goes in after the last of the
//! data.
//!
//! So a file is written in pieces of [`BLOCK_BYTES`], all full but the
//! last one or two, and a picture that compresses to less than a block,
//! which most diagrams do, is one write. The compressor is handed the
//! scanlines as they come, in blocks, and has a state of a fixed size;
//! nothing here grows with the picture.

use std::io::{self, Write};

use flate2::{Compress, FlushCompress, Status};

use super::chunk::{
    self, BitDepth, CHECK_BYTES, ChunkKind, END_BYTES, HEADER_BYTES, PREFIX_BYTES, SIGNATURE,
};
use super::compression::Compression;
use crate::export::rows::BLOCK_BYTES;

/// The smallest buffer a file can pass through: the signature, the header
/// and an image-data chunk with one byte of data.
const SMALLEST_BLOCK_BYTES: usize = SIGNATURE.len() + HEADER_BYTES + PREFIX_BYTES + 1 + CHECK_BYTES;

/// A PNG file in the making.
pub(super) struct ImageWriter<W: Write> {
    writer: W,
    compressor: Compress,
    /// The bytes of the file that are not written yet: whole chunks, then
    /// the image-data chunk that is being filled. Its length is the size
    /// of a piece of the file.
    block: Box<[u8]>,
    /// How many bytes of `block` are in use.
    filled: usize,
    /// Where in `block` the image-data chunk that is being filled begins.
    chunk_start: usize,
}

impl<W: Write> ImageWriter<W> {
    /// The file of a picture of `width` by `height` pixels of `depth`, to
    /// be written to `writer`. Nothing is written yet.
    pub(super) fn new(
        writer: W,
        width: u32,
        height: u32,
        depth: BitDepth,
        compression: Compression,
    ) -> Self {
        Self::with_block_bytes(writer, width, height, depth, compression, BLOCK_BYTES)
    }

    /// The same, written in pieces of `block_bytes`.
    fn with_block_bytes(
        writer: W,
        width: u32,
        height: u32,
        depth: BitDepth,
        compression: Compression,
        block_bytes: usize,
    ) -> Self {
        assert!(block_bytes >= SMALLEST_BLOCK_BYTES, "room for the header and a byte of data");
        let level = flate2::Compression::new(compression.level());
        let mut image = Self {
            writer,
            // With the zlib wrapper, which PNG requires.
            compressor: Compress::new(level, true),
            block: vec![0; block_bytes].into_boxed_slice(),
            filled: 0,
            chunk_start: 0,
        };
        image.put(&SIGNATURE);
        image.put(&chunk::header(width, height, depth));
        image.open_chunk();
        image
    }

    /// Compresses `scanlines` into the file. They need not be whole.
    ///
    /// # Errors
    ///
    /// Fails if the writer does.
    pub(super) fn compress(&mut self, mut scanlines: &[u8]) -> io::Result<()> {
        while !scanlines.is_empty() {
            let (consumed, _) = self.deflate(scanlines, FlushCompress::None)?;
            scanlines = &scanlines[consumed..];
        }
        Ok(())
    }

    /// Ends the compressed stream and the file, and writes what is left of
    /// it.
    ///
    /// # Errors
    ///
    /// Fails if the writer does.
    pub(super) fn finish(mut self) -> io::Result<()> {
        loop {
            let (_, status) = self.deflate(&[], FlushCompress::Finish)?;
            match status {
                Status::StreamEnd => break,
                Status::Ok | Status::BufError => {}
            }
        }
        self.close_chunk();
        if self.block.len() - self.filled < END_BYTES {
            self.write_block()?;
        }
        self.put(&chunk::end());
        self.write_block()
    }

    /// Runs the compressor once: from `input` into the open chunk, which
    /// is first given room if it has none. Returns how much of the input
    /// was taken and what the compressor said.
    fn deflate(&mut self, input: &[u8], flush: FlushCompress) -> io::Result<(usize, Status)> {
        // The check of the chunk must fit behind its data.
        let limit = self.block.len() - CHECK_BYTES;
        if self.filled >= limit {
            self.close_chunk();
            self.write_block()?;
            self.open_chunk();
        }
        let (taken_before, given_before) =
            (self.compressor.total_in(), self.compressor.total_out());
        let status = self.compressor.compress(input, &mut self.block[self.filled..limit], flush)?;
        // Both are at most the length of a slice.
        let taken = (self.compressor.total_in() - taken_before) as usize;
        let given = (self.compressor.total_out() - given_before) as usize;
        self.filled += given;
        match status {
            Status::StreamEnd => {}
            Status::Ok | Status::BufError => {
                if taken == 0 && given == 0 {
                    // With input or an end to work on and room for the
                    // result, a compressor that does nothing is broken;
                    // say so rather than ask it again for ever.
                    return Err(io::Error::other(
                        "the compressor neither took scanlines nor gave bytes",
                    ));
                }
            }
        }
        Ok((taken, status))
    }

    /// Appends `bytes` to the block. There is room: every caller has seen
    /// to it.
    fn put(&mut self, bytes: &[u8]) {
        self.block[self.filled..self.filled + bytes.len()].copy_from_slice(bytes);
        self.filled += bytes.len();
    }

    /// Begins an image-data chunk at the end of the block. Its length is
    /// not known yet.
    fn open_chunk(&mut self) {
        self.chunk_start = self.filled;
        self.put(&chunk::prefix(ChunkKind::ImageData, 0));
    }

    /// Closes the open chunk: fills in its length and appends its check.
    /// A chunk that received no data is taken back instead; the stream
    /// has at least its two bytes of header, so one chunk always stays.
    fn close_chunk(&mut self) {
        let data = self.chunk_start + PREFIX_BYTES;
        let data_bytes = self.filled - data;
        if data_bytes == 0 {
            self.filled = self.chunk_start;
            return;
        }
        let length = u32::try_from(data_bytes).expect("a chunk is shorter than a block");
        self.block[self.chunk_start..data]
            .copy_from_slice(&chunk::prefix(ChunkKind::ImageData, length));
        let check = chunk::check(&self.block[self.chunk_start + 4..self.filled]);
        self.put(&check);
    }

    /// Writes the block, in one piece, and empties it.
    fn write_block(&mut self) -> io::Result<()> {
        self.writer.write_all(&self.block[..self.filled])?;
        self.filled = 0;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;
    use crate::export::png::testing::{chunks, decode, kinds, scanlines};

    /// A writer that keeps every piece it is given, and can be made to
    /// fail at one of them.
    #[derive(Default)]
    struct Pieces {
        pieces: Vec<Vec<u8>>,
        /// The piece that is refused, counted from zero.
        refused: Option<usize>,
        /// How often the writer was called after it had refused a piece.
        calls_after_refusal: usize,
        has_refused: bool,
    }

    impl Write for Pieces {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.has_refused {
                self.calls_after_refusal += 1;
            }
            if self.refused == Some(self.pieces.len()) {
                self.has_refused = true;
                return Err(io::Error::from(io::ErrorKind::StorageFull));
            }
            self.pieces.push(bytes.to_vec());
            Ok(bytes.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// The scanlines of a picture of noise, 72 pixels wide and `height`
    /// high: nine bytes a row behind the filter type.
    fn noisy_scanlines(height: u32) -> Vec<u8> {
        let mut state = 0x9E37_79B9_u32;
        let mut noise = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state.to_le_bytes()[1]
        };
        let mut scanlines = Vec::new();
        for _ in 0..height {
            let mut scanline = [2_u8; 10];
            scanline[1..].fill_with(&mut noise);
            scanlines.extend_from_slice(&scanline);
        }
        scanlines
    }

    /// Writes the picture whose scanlines are given, fed in the given
    /// pieces, as a file in blocks of `block_bytes`.
    fn written(
        height: u32,
        fed: &[&[u8]],
        compression: Compression,
        block_bytes: usize,
        mut pieces: Pieces,
    ) -> (io::Result<()>, Pieces) {
        let result = (|| {
            let mut image = ImageWriter::with_block_bytes(
                &mut pieces,
                72,
                height,
                BitDepth::One,
                compression,
                block_bytes,
            );
            for scanlines in fed {
                image.compress(scanlines)?;
            }
            image.finish()
        })();
        (result, pieces)
    }

    #[test]
    fn a_picture_that_fits_one_block_is_one_write() {
        let picture = noisy_scanlines(150);
        for compression in Compression::ALL {
            let (result, written) =
                written(150, &[&picture], compression, BLOCK_BYTES, Pieces::default());
            result.unwrap();
            assert_eq!(written.pieces.len(), 1);
            let file = &written.pieces[0];
            assert_eq!(kinds(file), ["IHDR", "IDAT", "IEND"]);
            assert_eq!(scanlines(file), picture);
        }
    }

    #[test]
    fn every_piece_but_the_last_two_fills_a_block_whatever_its_size() {
        let picture = noisy_scanlines(150);
        let mut only_the_end_was_left = 0;
        for block_bytes in SMALLEST_BLOCK_BYTES..=400 {
            let (result, written) =
                written(150, &[&picture], Compression::Small, block_bytes, Pieces::default());
            result.unwrap();
            let pieces = &written.pieces;
            let file = pieces.concat();

            // The compressed noise is some 1 400 bytes: several blocks.
            assert!(pieces.len() >= 4, "{} pieces of {block_bytes}", pieces.len());
            let (full, last_two) = pieces.split_at(pieces.len() - 2);
            for piece in full {
                assert_eq!(piece.len(), block_bytes);
            }
            for piece in last_two {
                assert!(!piece.is_empty() && piece.len() <= block_bytes);
            }
            assert!(pieces.len() <= file.len().div_ceil(block_bytes) + 1);
            if pieces[pieces.len() - 1].len() == END_BYTES {
                only_the_end_was_left += 1;
            }

            // The chunks are sound, none is empty, and they hold the
            // picture.
            let chunks = chunks(&file);
            assert_eq!(chunks[0].letters, *b"IHDR");
            assert_eq!(chunks[chunks.len() - 1].letters, *b"IEND");
            for chunk in &chunks[1..chunks.len() - 1] {
                assert_eq!(chunk.letters, *b"IDAT");
                assert!(!chunk.data.is_empty(), "an empty chunk in blocks of {block_bytes}");
                assert!(chunk.data.len() <= block_bytes - PREFIX_BYTES - CHECK_BYTES);
            }
            assert_eq!(scanlines(&file), picture);
            let decoded = decode(&file);
            assert_eq!((decoded.width, decoded.height), (72, 150));
        }
        // Some block sizes leave no room for the end behind the last of
        // the data, so that it is written alone.
        assert!(only_the_end_was_left > 0);
    }

    #[test]
    fn a_block_too_small_for_the_header_and_a_byte_of_data_is_refused() {
        let smallest = Pieces::default();
        let _ = ImageWriter::with_block_bytes(smallest, 1, 1, BitDepth::One, Compression::Fast, 46);
        let too_small = std::panic::catch_unwind(|| {
            let _ = ImageWriter::with_block_bytes(
                Vec::new(),
                1,
                1,
                BitDepth::One,
                Compression::Fast,
                45,
            );
        });
        assert!(too_small.is_err());
    }

    #[test]
    fn a_chunk_that_received_no_data_is_taken_back() {
        let mut image = ImageWriter::with_block_bytes(
            Pieces::default(),
            72,
            1,
            BitDepth::One,
            Compression::Fast,
            64,
        );
        let before = SIGNATURE.len() + HEADER_BYTES;
        assert_eq!((image.chunk_start, image.filled), (before, before + PREFIX_BYTES));
        image.close_chunk();
        assert_eq!(image.filled, before, "the prefix of the empty chunk is gone");

        // With data it stays, and gets its length and its check.
        image.open_chunk();
        image.put(&[0xAB, 0xCD]);
        image.close_chunk();
        assert_eq!(image.filled, before + PREFIX_BYTES + 2 + CHECK_BYTES);
        let chunk = &image.block[before..image.filled];
        assert_eq!(chunk[..10], [0, 0, 0, 2, b'I', b'D', b'A', b'T', 0xAB, 0xCD]);
        assert_eq!(chunk[10..], chunk::check(b"IDAT\xAB\xCD"));
    }

    #[test]
    fn a_compressor_that_does_nothing_is_an_error_and_not_an_endless_loop() {
        // Nothing to take and no end to work towards: the compressor has
        // no reason to do anything, and says so.
        let mut image = ImageWriter::with_block_bytes(
            Pieces::default(),
            72,
            1,
            BitDepth::One,
            Compression::Fast,
            64,
        );
        let error = image.deflate(&[], FlushCompress::None).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Other);
        assert_eq!(error.to_string(), "the compressor neither took scanlines nor gave bytes");
        assert!(image.writer.pieces.is_empty());
    }

    #[test]
    fn nothing_is_written_after_the_writer_has_failed() {
        let picture = noisy_scanlines(150);
        let (result, whole) = written(150, &[&picture], Compression::Small, 64, Pieces::default());
        result.unwrap();
        let count = whole.pieces.len();
        assert!(count > 20);
        for refused in [0, 1, count / 2, count - 2, count - 1] {
            let failing = Pieces { refused: Some(refused), ..Pieces::default() };
            let (result, written) = written(150, &[&picture], Compression::Small, 64, failing);
            let error = result.unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::StorageFull, "piece {refused}");
            assert_eq!(written.calls_after_refusal, 0, "piece {refused}");
            // What was written before is the beginning of the file.
            assert_eq!(written.pieces[..], whole.pieces[..refused]);
        }
    }

    proptest! {
        /// The file does not depend on the pieces the scanlines come in.
        #[test]
        fn the_file_is_the_same_however_the_scanlines_are_cut(
            height in 1_u32..60,
            cuts in proptest::collection::vec(1_usize..200, 0..12),
            block_bytes in SMALLEST_BLOCK_BYTES..300,
            fast in any::<bool>(),
        ) {
            let compression = if fast { Compression::Fast } else { Compression::Small };
            let picture = noisy_scanlines(height);
            let (result, whole) =
                written(height, &[&picture], compression, block_bytes, Pieces::default());
            result.unwrap();

            let mut fed = Vec::new();
            let mut rest = &picture[..];
            for cut in cuts {
                let (piece, after) = rest.split_at(cut.min(rest.len()));
                fed.push(piece);
                rest = after;
            }
            fed.push(rest);
            let (result, cut) = written(height, &fed, compression, block_bytes, Pieces::default());
            result.unwrap();

            prop_assert_eq!(cut.pieces.concat(), whole.pieces.concat());
            prop_assert_eq!(scanlines(&whole.pieces.concat()), picture);
        }
    }
}
