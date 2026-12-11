//! PNG images with one bit per pixel.
//!
//! The image is greyscale with a bit depth of one, the smallest form PNG
//! has: a scanline packs eight pixels into a byte exactly as a
//! [`Bitmap`] stores them. In such an image **a one is white**, the opposite
//! of PBM, so here it is black lines on a white background that flip the
//! bits.

use std::io::{self, Write};

use ::png::{BitDepth, ColorType, Encoder, Filter};

use super::{Polarity, write_packed_rows};
use crate::bitmap::Bitmap;

/// Writes `bitmap` as a PNG image.
///
/// # Errors
///
/// Fails if `writer` does, or if the bitmap cannot be a PNG image: the
/// format has no empty images and none wider or higher than 2³¹ − 1 pixels.
pub fn write(bitmap: &Bitmap, polarity: Polarity, writer: impl Write) -> io::Result<()> {
    let dimensions = bitmap.dimensions();
    if dimensions.pixel_count() == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("a PNG image has at least one pixel, the bitmap is {dimensions}"),
        ));
    }
    let mut encoder = Encoder::new(writer, dimensions.width.get(), dimensions.height.get());
    encoder.set_color(ColorType::Grayscale);
    encoder.set_depth(BitDepth::One);
    // Filters predict a byte from its neighbours, which helps with smooth
    // samples and only costs time on packed bits.
    encoder.set_filter(Filter::NoFilter);
    let mut image = encoder.write_header()?;
    let mut scanlines = image.stream_writer()?;
    write_packed_rows(bitmap, polarity.lines_are_white(), &mut scanlines)?;
    scanlines.finish()?;
    image.finish()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use ::png::Decoder;
    use proptest::prelude::*;

    use super::*;
    use crate::bitmap::tests::{arbitrary_bitmap, bitmap_of};
    use crate::export::tests_support::FailingWriter;

    /// A decoded PNG image: its header and its scanlines, still packed.
    struct Decoded {
        width: u32,
        height: u32,
        color: ColorType,
        depth: BitDepth,
        scanlines: Vec<u8>,
    }

    fn encode(bitmap: &Bitmap, polarity: Polarity) -> Vec<u8> {
        let mut file = Vec::new();
        write(bitmap, polarity, &mut file).unwrap();
        file
    }

    fn decode(file: &[u8]) -> Decoded {
        let mut reader = Decoder::new(Cursor::new(file)).read_info().expect("a PNG header");
        let mut scanlines = vec![0; reader.output_buffer_size().expect("a small image")];
        let frame = reader.next_frame(&mut scanlines).expect("image data");
        scanlines.truncate(frame.buffer_size());
        Decoded {
            width: frame.width,
            height: frame.height,
            color: frame.color_type,
            depth: frame.bit_depth,
            scanlines,
        }
    }

    /// The identity, `λx. x`.
    fn identity() -> Bitmap {
        bitmap_of(&["###", ".#.", ".#."])
    }

    #[test]
    fn the_image_is_one_bit_greyscale() {
        let file = encode(&identity(), Polarity::LightOnDark);
        assert_eq!(&file[..8], b"\x89PNG\r\n\x1a\n");
        let decoded = decode(&file);
        assert_eq!((decoded.width, decoded.height), (3, 3));
        assert_eq!(decoded.color, ColorType::Grayscale);
        assert_eq!(decoded.depth, BitDepth::One);
    }

    #[test]
    fn white_is_one() {
        let white_lines = decode(&encode(&identity(), Polarity::LightOnDark));
        assert_eq!(white_lines.scanlines, [0b1110_0000, 0b0100_0000, 0b0100_0000]);
        let black_lines = decode(&encode(&identity(), Polarity::DarkOnLight));
        assert_eq!(black_lines.scanlines, [0b0000_0000, 0b1010_0000, 0b1010_0000]);
    }

    #[test]
    fn an_empty_bitmap_cannot_be_a_png_image() {
        for empty in [bitmap_of(&[]), bitmap_of(&["", ""])] {
            let mut file = Vec::new();
            let error = write(&empty, Polarity::LightOnDark, &mut file).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
            assert!(error.to_string().starts_with("a PNG image has at least one pixel"));
            assert!(file.is_empty(), "nothing is written for an image that cannot exist");
        }
    }

    #[test]
    fn a_failing_writer_is_reported() {
        for budget in [0, 8, 40, 60] {
            let result = write(&identity(), Polarity::LightOnDark, FailingWriter::after(budget));
            assert!(result.is_err(), "writing stopped after {budget} bytes");
        }
    }

    proptest! {
        #[test]
        fn decoding_gives_back_the_bitmap(bitmap in arbitrary_bitmap(70, 12)) {
            prop_assume!(bitmap.dimensions().pixel_count() > 0);
            let dimensions = bitmap.dimensions();

            let white_lines = decode(&encode(&bitmap, Polarity::LightOnDark));
            prop_assert_eq!(white_lines.width, dimensions.width.get());
            prop_assert_eq!(white_lines.height, dimensions.height.get());
            prop_assert_eq!(&white_lines.scanlines[..], bitmap.as_bytes());

            let black_lines = decode(&encode(&bitmap, Polarity::DarkOnLight));
            for (row, packed) in black_lines.scanlines.chunks(bitmap.bytes_per_row()).enumerate() {
                for column in 0..dimensions.width.get() {
                    let white = packed[column as usize / 8] & (0x80 >> (column % 8)) != 0;
                    let lit = bitmap
                        .get(crate::Column::new(column), crate::Row::new(row as u32))
                        .unwrap();
                    prop_assert_eq!(white, !lit);
                }
            }
        }
    }
}
