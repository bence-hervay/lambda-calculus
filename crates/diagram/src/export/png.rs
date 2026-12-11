//! PNG images with one bit per pixel.
//!
//! The image is greyscale with a bit depth of one, the smallest form PNG
//! has: a scanline packs eight pixels into a byte exactly as a
//! [`Bitmap`] stores them. In such an image **a one is white**, the opposite
//! of PBM, so here it is black lines on a white background that flip the
//! bits. The only two colours are pure black and pure white.
//!
//! # Filter and compression
//!
//! Every scanline is written with the *Up* filter, which stores a row as
//! its difference from the row above. Diagrams are made of vertical lines
//! and of long stretches where nothing changes from one row to the next,
//! and an enlarged picture repeats every row outright, so the differences
//! are almost all zero. Measured on diagrams of 1 to 430 megapixels against
//! no filter at the same compression level, Up makes enlarged pictures two
//! to six times smaller and up to three times faster to write, and
//! pictures at the original size between 15% larger and 50% smaller. The
//! adaptive choice among all five filters costs time and never gained 5%.
//!
//! The filtered rows are compressed with zlib at the level the
//! [`Compression`] names.

use std::io::{self, Write};

use ::png::{BitDepth, ColorType, DeflateCompression, Encoder, EncodingError, Filter};
use lambda_term::option::named_option;

use super::error::ExportError;
use super::format::RasterFormat;
use super::options::ExportOptions;
use super::polarity::Shade;
use super::rows::{Bits, RowAlignment, RowFormat, RowOrder, Rows};
use crate::bitmap::Bitmap;

/// How hard a PNG image is compressed. Both settings store the same
/// pixels.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Compression {
    /// zlib level 1. Three to five times faster than [`Small`](Self::Small)
    /// for files between one and a half and three times the size: the
    /// setting for many frames, or for pictures that will not be kept.
    Fast,
    /// zlib level 6. Files a few hundred times smaller than the packed
    /// bits. Higher levels take up to twice as long and gain nothing on
    /// diagrams.
    #[default]
    Small,
}

named_option! {
    Compression: "compression" {
        Fast => "fast",
        Small => "small",
    }
}

impl Compression {
    /// The zlib level the setting stands for.
    const fn level(self) -> u8 {
        match self {
            Self::Fast => 1,
            Self::Small => 6,
        }
    }
}

/// Writes `bitmap` as a PNG image: white lines on black, at the original
/// size, as [small](Compression::Small) as it gets.
///
/// # Errors
///
/// Fails, before writing anything, if the bitmap has no pixels or is larger
/// than a PNG image can be. Fails if `writer` does.
pub fn write(bitmap: &Bitmap, writer: impl Write) -> Result<(), ExportError> {
    write_with(bitmap, ExportOptions::default(), Compression::default(), writer)
}

/// Writes `bitmap` as a PNG image, as `options` say, compressed as
/// `compression` says.
///
/// # Errors
///
/// Fails, before writing anything, if the bitmap has no pixels, if the
/// enlarged picture is larger than a PNG image can be, or if there is no
/// memory for one enlarged row. Fails if `writer` does.
pub fn write_with(
    bitmap: &Bitmap,
    options: ExportOptions,
    compression: Compression,
    writer: impl Write,
) -> Result<(), ExportError> {
    let scaled = RasterFormat::Png.check(bitmap.dimensions(), options.scale)?;
    let format = RowFormat {
        bits: Bits::showing(options.polarity, Shade::White),
        order: RowOrder::TopDown,
        alignment: RowAlignment::Byte,
    };
    let rows = Rows::new(bitmap, options.scale, format)?;

    let fits = "the picture was checked against the limits of the format";
    let width = u32::try_from(scaled.width).expect(fits);
    let height = u32::try_from(scaled.height).expect(fits);
    let mut encoder = Encoder::new(writer, width, height);
    encoder.set_color(ColorType::Grayscale);
    encoder.set_depth(BitDepth::One);
    encoder.set_filter(Filter::Up);
    encoder.set_deflate_compression(DeflateCompression::Level(compression.level()));
    let mut image = encoder.write_header().map_err(input_output_error)?;
    let mut scanlines = image.stream_writer().map_err(input_output_error)?;
    rows.write_to(&mut scanlines)?;
    scanlines.finish().map_err(input_output_error)?;
    image.finish().map_err(input_output_error)?;
    Ok(())
}

/// The error of the writer inside an error of the encoder, as it was
/// reported. The picture has been checked against everything else the
/// encoder could object to.
fn input_output_error(error: EncodingError) -> io::Error {
    match error {
        EncodingError::IoError(error) => error,
        other => io::Error::other(other.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use ::png::Decoder;
    use proptest::prelude::*;

    use super::*;
    use crate::bitmap::PixelLimit;
    use crate::export::Polarity;
    use crate::geometry::{Column, Row, Scale};
    use crate::testing::{FailingWriter, arbitrary_bitmap, bitmap_of, dimensions};

    /// A decoded PNG image: its header and its scanlines, still packed.
    struct Decoded {
        width: u32,
        height: u32,
        color: ColorType,
        depth: BitDepth,
        scanlines: Vec<u8>,
    }

    fn options(polarity: Polarity, scale: u32) -> ExportOptions {
        ExportOptions { polarity, scale: Scale::new(scale).expect("a nonzero factor") }
    }

    fn encode(bitmap: &Bitmap, options: ExportOptions, compression: Compression) -> Vec<u8> {
        let mut file = Vec::new();
        write_with(bitmap, options, compression, &mut file).unwrap();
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
    fn the_settings_have_names() {
        assert_eq!(Compression::ALL, [Compression::Fast, Compression::Small]);
        assert_eq!(Compression::NAMES, ["fast", "small"]);
        assert_eq!("fast".parse(), Ok(Compression::Fast));
        assert_eq!("best".parse::<Compression>().unwrap_err().kind, "compression");
        assert_eq!(Compression::default(), Compression::Small);
    }

    #[test]
    fn the_image_is_one_bit_greyscale() {
        let mut file = Vec::new();
        write(&identity(), &mut file).unwrap();
        assert_eq!(&file[..8], b"\x89PNG\r\n\x1a\n");
        let decoded = decode(&file);
        assert_eq!((decoded.width, decoded.height), (3, 3));
        assert_eq!(decoded.color, ColorType::Grayscale);
        assert_eq!(decoded.depth, BitDepth::One);
        let default = options(Polarity::LightOnDark, 1);
        assert_eq!(file, encode(&identity(), default, Compression::Small));
    }

    #[test]
    fn the_header_says_one_bit_greyscale_without_interlacing() {
        let file = encode(&identity(), options(Polarity::LightOnDark, 1), Compression::Small);
        // The signature, then the first chunk: thirteen bytes of IHDR.
        assert_eq!(file[8..16], [0, 0, 0, 13, b'I', b'H', b'D', b'R']);
        assert_eq!(file[16..24], [0, 0, 0, 3, 0, 0, 0, 3], "width and height");
        assert_eq!(file[24..29], [1, 0, 0, 0, 0], "depth, colour type, methods, interlace");
        assert_eq!(file[file.len() - 12..file.len() - 4], [0, 0, 0, 0, b'I', b'E', b'N', b'D']);
    }

    #[test]
    fn white_is_one() {
        let white = encode(&identity(), options(Polarity::LightOnDark, 1), Compression::Small);
        assert_eq!(decode(&white).scanlines, [0b1110_0000, 0b0100_0000, 0b0100_0000]);
        let black = encode(&identity(), options(Polarity::DarkOnLight, 1), Compression::Small);
        assert_eq!(decode(&black).scanlines, [0b0000_0000, 0b1010_0000, 0b1010_0000]);
    }

    #[test]
    fn both_settings_store_the_same_pixels() {
        let row = format!("{}#{}", ".".repeat(300), "#.".repeat(150));
        let bitmap = bitmap_of(&[row.as_str(); 40]);
        let default = options(Polarity::LightOnDark, 4);
        let fast = encode(&bitmap, default, Compression::Fast);
        let small = encode(&bitmap, default, Compression::Small);
        assert_eq!(decode(&fast).scanlines, decode(&small).scanlines);
        assert!(small.len() <= fast.len());
        // Forty rows of 2 404 pixels, each repeated four times: 48 kilobytes.
        let packed = 160 * 2404_usize.div_ceil(8);
        assert!(small.len() < packed / 50, "{} bytes for {packed} packed", small.len());
    }

    #[test]
    fn an_empty_bitmap_cannot_be_a_png_image() {
        for empty in [bitmap_of(&[]), bitmap_of(&["", ""])] {
            let mut file = Vec::new();
            let error = write(&empty, &mut file).unwrap_err();
            assert!(matches!(
                error,
                ExportError::EmptyImage { format: RasterFormat::Png, dimensions }
                    if dimensions == empty.dimensions()
            ));
            assert!(file.is_empty(), "nothing is written for an image that cannot exist");
        }
    }

    #[test]
    fn a_picture_too_large_for_the_format_is_refused_before_anything_is_written() {
        let tower = Bitmap::new(dimensions(3, 1 << 20), PixelLimit::DEFAULT).unwrap();
        let scale = Scale::new(2048).unwrap();
        let enlarged = ExportOptions { scale, ..ExportOptions::default() };
        let mut file = Vec::new();
        let error = write_with(&tower, enlarged, Compression::Fast, &mut file).unwrap_err();
        assert!(matches!(
            error,
            ExportError::TooLargeForFormat { format: RasterFormat::Png, dimensions, scale: refused }
                if dimensions == tower.dimensions() && refused == scale
        ));
        assert!(file.is_empty());
    }

    #[test]
    fn a_failing_writer_is_reported() {
        // The encoder passes the writer's error on, sometimes as text only.
        let full = io::Error::from(io::ErrorKind::StorageFull).to_string();
        for budget in [0, 8, 40, 60] {
            let error = write(&identity(), FailingWriter::after(budget)).unwrap_err();
            assert!(
                matches!(&error, ExportError::Io(inner) if inner.to_string() == full),
                "writing stopped after {budget} bytes: {error:?}"
            );
        }
        let error = write(&identity(), FailingWriter::after(0)).unwrap_err();
        assert!(matches!(error, ExportError::Io(inner)
            if inner.kind() == io::ErrorKind::StorageFull));
    }

    proptest! {
        #[test]
        fn decoding_gives_back_the_bitmap(bitmap in arbitrary_bitmap(70, 12)) {
            prop_assume!(!bitmap.dimensions().is_empty());
            let dimensions = bitmap.dimensions();
            for compression in Compression::ALL {
                let white_lines =
                    decode(&encode(&bitmap, options(Polarity::LightOnDark, 1), compression));
                prop_assert_eq!(white_lines.width, dimensions.width.get());
                prop_assert_eq!(white_lines.height, dimensions.height.get());
                prop_assert_eq!(&white_lines.scanlines[..], bitmap.as_bytes());

                let black_lines =
                    decode(&encode(&bitmap, options(Polarity::DarkOnLight, 1), compression));
                let rows = black_lines.scanlines.chunks(bitmap.bytes_per_row());
                for (row, packed) in (0..).zip(rows) {
                    for column in 0..dimensions.width.get() {
                        let white = packed[column as usize / 8] & (0x80 >> (column % 8)) != 0;
                        let pixel = bitmap.get(Column::new(column), Row::new(row)).unwrap();
                        prop_assert_eq!(white, !pixel.is_lit());
                    }
                }
            }
        }

        /// Enlarging while writing gives, byte for byte, the file of the
        /// enlarged bitmap.
        #[test]
        fn a_file_written_at_a_scale_is_the_file_of_the_enlarged_bitmap(
            bitmap in arbitrary_bitmap(40, 6),
            factor in 1_u32..=6,
        ) {
            prop_assume!(!bitmap.dimensions().is_empty());
            let scale = Scale::new(factor).unwrap();
            let enlarged = bitmap.upscaled(scale, PixelLimit::DEFAULT).unwrap();
            for polarity in Polarity::ALL {
                for compression in Compression::ALL {
                    let streamed = encode(&bitmap, ExportOptions { polarity, scale }, compression);
                    let whole = encode(&enlarged, options(polarity, 1), compression);
                    prop_assert_eq!(streamed, whole);
                }
            }
        }
    }
}
