//! The pieces a PNG file is made of.
//!
//! A file is a [signature](SIGNATURE) of eight bytes followed by chunks. A
//! chunk is
//!
//! ```text
//! bytes  field
//!     4  the length of the data, most significant byte first
//!     4  the kind of chunk, as four letters
//!     …  the data
//!     4  a check: the CRC-32 of the letters and the data
//! ```
//!
//! The writer makes the three kinds a picture cannot do without, which
//! [`ChunkKind`] names: one header, the image data in as many chunks as it
//! takes, and the end.

use flate2::Crc;

/// The eight bytes every PNG file begins with.
pub(super) const SIGNATURE: [u8; 8] = *b"\x89PNG\r\n\x1a\n";

/// The bytes of a chunk before its data: the length and the letters.
pub(super) const PREFIX_BYTES: usize = 8;

/// The bytes of a chunk after its data: the check.
pub(super) const CHECK_BYTES: usize = 4;

/// The bytes of the data of a header.
const HEADER_DATA_BYTES: usize = 13;

/// The bytes of the header chunk.
pub(super) const HEADER_BYTES: usize = PREFIX_BYTES + HEADER_DATA_BYTES + CHECK_BYTES;

/// The bytes of the chunk that ends a file. It has no data.
pub(super) const END_BYTES: usize = PREFIX_BYTES + CHECK_BYTES;

/// The kinds of chunk the writer makes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum ChunkKind {
    /// The size of the picture and the form of its pixels. Always first.
    Header,
    /// A piece of the compressed scanlines.
    ImageData,
    /// The end of the file. Always last, and always empty.
    End,
}

impl ChunkKind {
    /// The four letters that name the kind in a file.
    pub(super) const fn letters(self) -> [u8; 4] {
        match self {
            Self::Header => *b"IHDR",
            Self::ImageData => *b"IDAT",
            Self::End => *b"IEND",
        }
    }
}

/// What comes before the data of a chunk of `kind` with `data_bytes` of
/// data.
pub(super) fn prefix(kind: ChunkKind, data_bytes: u32) -> [u8; PREFIX_BYTES] {
    let mut prefix = [0; PREFIX_BYTES];
    prefix[..4].copy_from_slice(&data_bytes.to_be_bytes());
    prefix[4..].copy_from_slice(&kind.letters());
    prefix
}

/// What comes after the data of a chunk, given its letters followed by its
/// data.
pub(super) fn check(letters_and_data: &[u8]) -> [u8; CHECK_BYTES] {
    let mut check = Crc::new();
    check.update(letters_and_data);
    check.sum().to_be_bytes()
}

/// How many bits a pixel of a greyscale image takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum BitDepth {
    /// One bit: a pixel is black or white, eight to a byte.
    One,
    /// Eight bits: a pixel is one of 256 greys, a byte each.
    Eight,
}

impl BitDepth {
    /// The number of bits.
    pub(super) const fn bits(self) -> u8 {
        match self {
            Self::One => 1,
            Self::Eight => 8,
        }
    }
}

/// The header chunk of a greyscale picture of `width` by `height` pixels
/// of `depth`:
///
/// ```text
/// bytes  field
///     4  width in pixels
///     4  height in pixels
///     1  bit depth: 1 or 8
///     1  colour type: 0, greyscale
///     1  compression method: 0, zlib
///     1  filter method: 0, a filter type before every scanline
///     1  interlace method: 0, none
/// ```
pub(super) fn header(width: u32, height: u32, depth: BitDepth) -> [u8; HEADER_BYTES] {
    let data_bytes = u32::try_from(HEADER_DATA_BYTES).expect("thirteen");
    let mut chunk = [0; HEADER_BYTES];
    chunk[..8].copy_from_slice(&prefix(ChunkKind::Header, data_bytes));
    chunk[8..12].copy_from_slice(&width.to_be_bytes());
    chunk[12..16].copy_from_slice(&height.to_be_bytes());
    chunk[16..21].copy_from_slice(&[depth.bits(), 0, 0, 0, 0]);
    let check = check(&chunk[4..21]);
    chunk[21..].copy_from_slice(&check);
    chunk
}

/// The chunk that ends a file.
pub(super) fn end() -> [u8; END_BYTES] {
    let mut chunk = [0; END_BYTES];
    chunk[..8].copy_from_slice(&prefix(ChunkKind::End, 0));
    let check = check(&chunk[4..8]);
    chunk[8..].copy_from_slice(&check);
    chunk
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::export::png::testing::crc_32;

    #[test]
    fn the_signature_is_the_one_of_the_standard() {
        assert_eq!(SIGNATURE, [137, 80, 78, 71, 13, 10, 26, 10]);
    }

    #[test]
    fn a_prefix_is_the_length_and_then_the_letters() {
        assert_eq!(prefix(ChunkKind::ImageData, 0x0102_0304), [1, 2, 3, 4, b'I', b'D', b'A', b'T']);
        assert_eq!(prefix(ChunkKind::Header, 13), [0, 0, 0, 13, b'I', b'H', b'D', b'R']);
        assert_eq!(prefix(ChunkKind::End, 0), [0, 0, 0, 0, b'I', b'E', b'N', b'D']);
    }

    #[test]
    fn the_check_is_the_cyclic_redundancy_code_of_the_standard() {
        // The check value every description of CRC-32 gives.
        assert_eq!(check(b"123456789"), 0xCBF4_3926_u32.to_be_bytes());
        assert_eq!(check(b""), [0; 4]);
        for data in [&b"IEND"[..], b"IDAT\x00\xff\x80", &[0; 300]] {
            assert_eq!(check(data), crc_32(data).to_be_bytes());
        }
    }

    #[test]
    fn the_end_is_the_same_twelve_bytes_in_every_file() {
        assert_eq!(end(), [0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82]);
    }

    #[test]
    fn a_header_says_the_size_and_one_bit_greyscale_without_interlacing() {
        let chunk = header(0x0102_0304, 0x7FFF_FFFF, BitDepth::One);
        assert_eq!(chunk[..8], [0, 0, 0, 13, b'I', b'H', b'D', b'R']);
        assert_eq!(chunk[8..12], [1, 2, 3, 4], "the width, most significant byte first");
        assert_eq!(chunk[12..16], [0x7F, 0xFF, 0xFF, 0xFF], "the height");
        assert_eq!(chunk[16..21], [1, 0, 0, 0, 0], "depth, colour type, methods, interlace");
        assert_eq!(chunk[21..], crc_32(&chunk[4..21]).to_be_bytes());
    }

    #[test]
    fn the_header_of_a_single_pixel_is_the_one_other_encoders_write() {
        // The header of a 1 × 1 one-bit greyscale image, check included,
        // as it stands in files written by other programs.
        let expected = [
            0, 0, 0, 13, b'I', b'H', b'D', b'R', 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0x37, 0x6E,
            0xF9, 0x24,
        ];
        assert_eq!(header(1, 1, BitDepth::One), expected);
    }

    #[test]
    fn a_header_of_greys_says_eight_bits_and_nothing_else_changes() {
        let one = header(640, 480, BitDepth::One);
        let eight = header(640, 480, BitDepth::Eight);
        assert_eq!(eight[16..21], [8, 0, 0, 0, 0]);
        assert_eq!(eight[..16], one[..16]);
        assert_eq!(eight[21..], crc_32(&eight[4..21]).to_be_bytes());
    }
}
