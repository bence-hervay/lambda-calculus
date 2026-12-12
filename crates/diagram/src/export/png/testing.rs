//! What the tests of the PNG writer read files with.
//!
//! Two readers that share no code with the writer: a walk over the chunks
//! of a file that checks every one against a CRC-32 computed bit by bit,
//! and the decoder of the `png` crate, told to verify the checks of the
//! chunks and of the zlib stream.

use std::io::{Cursor, Read};

use ::png::{BitDepth, ColorType, Decoder, DecodingError};
use flate2::read::ZlibDecoder;

/// The CRC-32 of `bytes`, as the PNG standard defines it, one bit at a
/// time.
pub(super) fn crc_32(bytes: &[u8]) -> u32 {
    let mut remainder = u32::MAX;
    for &byte in bytes {
        remainder ^= u32::from(byte);
        for _ in 0..8 {
            let low_bit_set = remainder & 1 == 1;
            remainder >>= 1;
            if low_bit_set {
                remainder ^= 0xEDB8_8320;
            }
        }
    }
    !remainder
}

/// One chunk of a file.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct Chunk {
    /// The four letters of its kind.
    pub letters: [u8; 4],
    /// Its data.
    pub data: Vec<u8>,
}

/// The chunks of `file`, in order.
///
/// # Panics
///
/// Panics unless the file is the signature followed by whole chunks with
/// the right checks and nothing after them.
pub(super) fn chunks(file: &[u8]) -> Vec<Chunk> {
    assert_eq!(file[..8], [0x89, b'P', b'N', b'G', b'\r', b'\n', 0x1A, b'\n'], "the signature");
    let mut chunks = Vec::new();
    let mut rest = &file[8..];
    while !rest.is_empty() {
        assert!(rest.len() >= 12, "{} stray bytes after the last chunk", rest.len());
        let length = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
        assert!(rest.len() >= 12 + length, "a chunk of {length} bytes runs past the end");
        let letters: [u8; 4] = rest[4..8].try_into().unwrap();
        let check = u32::from_be_bytes(rest[8 + length..12 + length].try_into().unwrap());
        let name = String::from_utf8_lossy(&letters).into_owned();
        assert_eq!(check, crc_32(&rest[4..8 + length]), "the check of chunk {name}");
        chunks.push(Chunk { letters, data: rest[8..8 + length].to_vec() });
        rest = &rest[12 + length..];
    }
    chunks
}

/// The letters of the chunks of `file`, in order, as text.
pub(super) fn kinds(file: &[u8]) -> Vec<String> {
    chunks(file).iter().map(|chunk| String::from_utf8_lossy(&chunk.letters).into_owned()).collect()
}

/// The scanlines of `file`: the data of its image-data chunks, joined and
/// decompressed.
///
/// # Panics
///
/// Panics if the data is not one whole zlib stream with the right check.
pub(super) fn scanlines(file: &[u8]) -> Vec<u8> {
    let compressed: Vec<u8> = chunks(file)
        .into_iter()
        .filter(|chunk| &chunk.letters == b"IDAT")
        .flat_map(|chunk| chunk.data)
        .collect();
    let mut decoder = ZlibDecoder::new(&compressed[..]);
    let mut scanlines = Vec::new();
    decoder.read_to_end(&mut scanlines).expect("a zlib stream");
    assert_eq!(decoder.total_in(), compressed.len() as u64, "bytes after the zlib stream");
    scanlines
}

/// A decoded PNG image: its header and its rows, still packed.
#[derive(Debug)]
pub(super) struct Decoded {
    pub width: u32,
    pub height: u32,
    pub color: ColorType,
    pub depth: BitDepth,
    pub interlaced: bool,
    pub rows: Vec<u8>,
}

/// Decodes `file` with the `png` crate, which is made to verify the check
/// of every chunk and of the zlib stream, and to read on to the end.
///
/// # Errors
///
/// Fails if the decoder finds anything wrong with the file.
pub(super) fn try_decode(file: &[u8]) -> Result<Decoded, DecodingError> {
    let mut decoder = Decoder::new(Cursor::new(file));
    decoder.ignore_checksums(false);
    let mut reader = decoder.read_info()?;
    let mut rows = vec![0; reader.output_buffer_size().expect("a small image")];
    let frame = reader.next_frame(&mut rows)?;
    rows.truncate(frame.buffer_size());
    let interlaced = reader.info().interlaced;
    reader.finish()?;
    Ok(Decoded {
        width: frame.width,
        height: frame.height,
        color: frame.color_type,
        depth: frame.bit_depth,
        interlaced,
        rows,
    })
}

/// Decodes `file`, which must be a sound PNG file.
pub(super) fn decode(file: &[u8]) -> Decoded {
    try_decode(file).expect("a sound PNG file")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bitwise_check_is_the_one_of_the_standard() {
        assert_eq!(crc_32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc_32(b"IEND"), 0xAE42_6082);
        assert_eq!(crc_32(b""), 0);
    }
}
