//! A bitmap as bytes, in a format chosen while the program runs.

use std::io::Write;

use super::error::ExportError;
use super::format::PictureFormat;
use super::options::ExportOptions;
use super::png::Compression;
use super::polarity::Polarity;
use super::{bmp, pbm, png, text};
use crate::bitmap::Bitmap;
use crate::geometry::{Dimensions, Scale};

/// How a bitmap is written: one of the formats that are made from a
/// bitmap, with exactly the options that format takes.
///
/// The module of each format has functions of its own, with the arguments
/// of that format. This enum is for code that learns the format while it
/// runs, from a command line or the name of a file: it carries the choice
/// and its options as one value, [checks](Self::check) what the format can
/// hold and [writes](Self::write) by calling the module.
///
/// ```
/// use lambda_diagram::export::BitmapEncoding;
/// use lambda_diagram::{PictureFormat, draw};
/// use lambda_term::{Index, TermStore};
///
/// let mut store = TermStore::new();
/// let x = store.var(Index::ZERO);
/// let identity = store.abs(x);
/// let bitmap = draw(&store, identity)?;
///
/// let encoding = BitmapEncoding::of(PictureFormat::PlainPbm).expect("made from a bitmap");
/// let mut file = Vec::new();
/// encoding.write(&bitmap, &mut file)?;
/// assert_eq!(file, b"P1\n3 3\n000\n101\n101\n");
/// // SVG is made from the segments, not from a bitmap.
/// assert_eq!(BitmapEncoding::of(PictureFormat::Svg), None);
/// # Ok::<(), lambda_diagram::Error>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BitmapEncoding {
    /// A raw portable bitmap, as [`pbm::write_raw_with`] writes it.
    Pbm {
        /// Colours and scale.
        export: ExportOptions,
    },
    /// A plain portable bitmap, as [`pbm::write_plain_with`] writes it.
    PlainPbm {
        /// Colours and scale.
        export: ExportOptions,
    },
    /// A Windows bitmap, as [`bmp::write_with`] writes it.
    Bmp {
        /// Colours and scale.
        export: ExportOptions,
    },
    /// A PNG image, as [`png::write_with`] writes it.
    Png {
        /// Colours and scale.
        export: ExportOptions,
        /// How hard the image is compressed.
        compression: Compression,
    },
    /// Unicode half blocks, as [`text::write_blocks`] writes them. They
    /// have neither colours nor a scale.
    Blocks,
    /// Underscores and bars, as [`text::write_ascii`] writes them. They
    /// have neither colours nor a scale.
    Ascii,
}

impl BitmapEncoding {
    /// `format` with the defaults of its options, or `None` if a picture in
    /// that format is not made from a bitmap: SVG, made from the segments,
    /// and the portable greymaps, made from a greymap.
    #[must_use]
    pub const fn of(format: PictureFormat) -> Option<Self> {
        let export = ExportOptions { polarity: Polarity::LightOnDark, scale: Scale::ONE };
        match format {
            PictureFormat::Pbm => Some(Self::Pbm { export }),
            PictureFormat::PlainPbm => Some(Self::PlainPbm { export }),
            PictureFormat::Bmp => Some(Self::Bmp { export }),
            PictureFormat::Png => Some(Self::Png { export, compression: Compression::Small }),
            PictureFormat::Blocks => Some(Self::Blocks),
            PictureFormat::Ascii => Some(Self::Ascii),
            PictureFormat::Svg | PictureFormat::Pgm | PictureFormat::PlainPgm => None,
        }
    }

    /// The format the bitmap is written in.
    #[must_use]
    pub const fn format(self) -> PictureFormat {
        match self {
            Self::Pbm { .. } => PictureFormat::Pbm,
            Self::PlainPbm { .. } => PictureFormat::PlainPbm,
            Self::Bmp { .. } => PictureFormat::Bmp,
            Self::Png { .. } => PictureFormat::Png,
            Self::Blocks => PictureFormat::Blocks,
            Self::Ascii => PictureFormat::Ascii,
        }
    }

    /// The colours and the scale the bitmap is written with, or `None` if
    /// the format has neither.
    #[must_use]
    pub const fn export(self) -> Option<ExportOptions> {
        match self {
            Self::Pbm { export }
            | Self::PlainPbm { export }
            | Self::Bmp { export }
            | Self::Png { export, .. } => Some(export),
            Self::Blocks | Self::Ascii => None,
        }
    }

    /// The same encoding with the colours and the scale of `export`, or
    /// `None` if the format has neither.
    #[must_use]
    pub const fn with_export(self, export: ExportOptions) -> Option<Self> {
        match self {
            Self::Pbm { .. } => Some(Self::Pbm { export }),
            Self::PlainPbm { .. } => Some(Self::PlainPbm { export }),
            Self::Bmp { .. } => Some(Self::Bmp { export }),
            Self::Png { compression, .. } => Some(Self::Png { export, compression }),
            Self::Blocks | Self::Ascii => None,
        }
    }

    /// The same encoding compressed as `compression` says, or `None` if
    /// the format has no such choice, which is so for all but PNG.
    #[must_use]
    pub const fn with_compression(self, compression: Compression) -> Option<Self> {
        match self {
            Self::Png { export, .. } => Some(Self::Png { export, compression }),
            Self::Pbm { .. }
            | Self::PlainPbm { .. }
            | Self::Bmp { .. }
            | Self::Blocks
            | Self::Ascii => None,
        }
    }

    /// Checks that the format can hold a bitmap of `dimensions`, enlarged
    /// as the encoding says.
    ///
    /// [`write`](Self::write) fails in the same cases before it writes
    /// anything. This is the check to run before a file is created for
    /// the picture, or before the bitmap is built. It only computes.
    ///
    /// # Errors
    ///
    /// Fails as [`RasterFormat::check`](super::RasterFormat::check) does for
    /// the formats that store pixels. The forms made of characters hold any
    /// bitmap.
    pub fn check(self, dimensions: Dimensions) -> Result<(), ExportError> {
        match (self.format().raster(), self.export()) {
            (Some(format), Some(export)) => format.check(dimensions, export.scale).map(|_| ()),
            // Characters are written line by line, however many there are.
            _ => Ok(()),
        }
    }

    /// Writes `bitmap` to `writer` as the encoding says.
    ///
    /// # Errors
    ///
    /// Fails, before writing anything, if the format cannot hold the
    /// bitmap. Fails if `writer` does.
    pub fn write(self, bitmap: &Bitmap, writer: impl Write) -> Result<(), ExportError> {
        match self {
            Self::Pbm { export } => pbm::write_raw_with(bitmap, export, writer)?,
            Self::PlainPbm { export } => pbm::write_plain_with(bitmap, export, writer)?,
            Self::Bmp { export } => bmp::write_with(bitmap, export, writer)?,
            Self::Png { export, compression } => {
                png::write_with(bitmap, export, compression, writer)?;
            }
            Self::Blocks => text::write_blocks(bitmap, writer)?,
            Self::Ascii => text::write_ascii(bitmap, writer)?,
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::*;
    use crate::export::RasterFormat;
    use crate::testing::{FailingWriter, bitmap_of, dimensions};

    /// `K = λx y. x`.
    fn k() -> Bitmap {
        bitmap_of(&["###", ".#.", "###", ".#.", ".#."])
    }

    fn written(encoding: BitmapEncoding, bitmap: &Bitmap) -> Vec<u8> {
        let mut file = Vec::new();
        encoding.write(bitmap, &mut file).unwrap();
        file
    }

    fn custom() -> ExportOptions {
        ExportOptions { polarity: Polarity::DarkOnLight, scale: Scale::new(3).unwrap() }
    }

    #[test]
    fn every_format_made_from_a_bitmap_is_an_encoding_with_the_defaults_of_its_options() {
        for format in PictureFormat::ALL {
            let Some(encoding) = BitmapEncoding::of(format) else {
                let others = [PictureFormat::Svg, PictureFormat::Pgm, PictureFormat::PlainPgm];
                assert!(others.contains(&format), "{format}");
                continue;
            };
            assert_eq!(encoding.format(), format);
            // The formats that store pixels have colours and a scale; the
            // forms made of characters have neither.
            assert_eq!(encoding.export().is_some(), format.raster().is_some(), "{format}");
            if let Some(export) = encoding.export() {
                assert_eq!(export, ExportOptions::default(), "{format}");
            }
        }
        let png = BitmapEncoding::of(PictureFormat::Png).unwrap();
        let compression = Compression::default();
        assert_eq!(png, BitmapEncoding::Png { export: ExportOptions::default(), compression });
    }

    #[test]
    fn an_encoding_writes_what_the_module_of_its_format_writes() {
        let bitmap = k();
        let export = custom();
        let module = |write: &dyn Fn(&mut Vec<u8>)| {
            let mut file = Vec::new();
            write(&mut file);
            file
        };
        assert_eq!(
            written(BitmapEncoding::Pbm { export }, &bitmap),
            module(&|file| pbm::write_raw_with(&bitmap, export, file).unwrap())
        );
        assert_eq!(
            written(BitmapEncoding::PlainPbm { export }, &bitmap),
            module(&|file| pbm::write_plain_with(&bitmap, export, file).unwrap())
        );
        assert_eq!(
            written(BitmapEncoding::Bmp { export }, &bitmap),
            module(&|file| bmp::write_with(&bitmap, export, file).unwrap())
        );
        for compression in Compression::ALL {
            assert_eq!(
                written(BitmapEncoding::Png { export, compression }, &bitmap),
                module(&|file| png::write_with(&bitmap, export, compression, file).unwrap())
            );
        }
        assert_eq!(written(BitmapEncoding::Blocks, &bitmap), "▀█▀\n▀█▀\n ▀\n".as_bytes());
        assert_eq!(written(BitmapEncoding::Ascii, &bitmap), b"___\n_|_\n |\n");
    }

    #[test]
    fn the_options_of_a_format_can_be_replaced_and_no_others() {
        let export = custom();
        for format in PictureFormat::ALL {
            let Some(encoding) = BitmapEncoding::of(format) else { continue };
            let with_export = encoding.with_export(export);
            assert_eq!(with_export.is_some(), format.raster().is_some(), "{format}");
            if let Some(changed) = with_export {
                assert_eq!(changed.export(), Some(export));
                assert_eq!(changed.format(), format);
            }
            let with_compression = encoding.with_compression(Compression::Fast);
            assert_eq!(with_compression.is_some(), format == PictureFormat::Png, "{format}");
        }
        let png = BitmapEncoding::of(PictureFormat::Png).unwrap();
        let fast = png.with_compression(Compression::Fast).unwrap().with_export(export).unwrap();
        assert_eq!(fast, BitmapEncoding::Png { export, compression: Compression::Fast });
    }

    #[test]
    fn the_check_is_that_of_the_format_at_the_scale_of_the_encoding() {
        let empty = dimensions(0, 4);
        let long = dimensions(1, 1 << 30);
        let twice = ExportOptions { scale: Scale::new(2).unwrap(), ..ExportOptions::default() };
        for format in PictureFormat::ALL {
            let Some(encoding) = BitmapEncoding::of(format) else { continue };
            let holds_nothing =
                matches!(format.raster(), Some(RasterFormat::Png | RasterFormat::Bmp));
            assert_eq!(encoding.check(empty).is_err(), holds_nothing, "{format}");
            assert!(encoding.check(dimensions(11, 9)).is_ok(), "{format}");
            // 2^30 rows are fine for PNG and too many once they are doubled.
            if format == PictureFormat::Png {
                assert!(encoding.check(long).is_ok());
                let error = encoding.with_export(twice).unwrap().check(long).unwrap_err();
                assert!(matches!(error, ExportError::TooLargeForFormat {
                    format: RasterFormat::Png, dimensions, scale
                } if dimensions == long && scale == twice.scale));
            }
        }
        // Characters hold any bitmap.
        let everything = dimensions(u32::MAX, u32::MAX);
        assert!(BitmapEncoding::Blocks.check(everything).is_ok());
        assert!(BitmapEncoding::Ascii.check(everything).is_ok());
    }

    #[test]
    fn a_bitmap_the_format_cannot_hold_is_refused_before_anything_is_written() {
        let empty = bitmap_of(&[]);
        for format in [PictureFormat::Png, PictureFormat::Bmp] {
            let encoding = BitmapEncoding::of(format).unwrap();
            let mut file = Vec::new();
            let error = encoding.write(&empty, &mut file).unwrap_err();
            assert!(matches!(error, ExportError::EmptyImage { .. }), "{format}");
            assert!(file.is_empty(), "{format}");
        }
    }

    #[test]
    fn a_failing_writer_is_reported_by_every_encoding() {
        for format in PictureFormat::ALL {
            let Some(encoding) = BitmapEncoding::of(format) else { continue };
            let error = encoding.write(&k(), FailingWriter::after(2)).unwrap_err();
            assert!(
                matches!(&error, ExportError::Io(inner) if inner.kind() == io::ErrorKind::StorageFull),
                "{format}: {error}"
            );
        }
    }
}
