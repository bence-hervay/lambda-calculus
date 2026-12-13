//! A greymap as bytes, in a format chosen while the program runs.

use std::io::Write;

use super::error::ExportError;
use super::format::{PictureFormat, RasterFormat};
use super::png::Compression;
use super::polarity::Polarity;
use super::{pgm, png};
use crate::geometry::{Dimensions, Scale};
use crate::greymap::Greymap;

/// How a greymap is written: one of the formats that hold greys, with
/// exactly the options that format takes.
///
/// The counterpart of [`BitmapEncoding`](super::BitmapEncoding) for a
/// picture drawn into a [frame](mod@crate::frame): it carries the choice
/// and its options as one value, [checks](Self::check) what the format can
/// hold and [writes](Self::write) by calling the module of the format.
///
/// ```
/// use lambda_diagram::export::GreymapEncoding;
/// use lambda_diagram::{Dimensions, Framing, Height, PictureFormat, Width, frame};
/// use lambda_term::{Index, TermStore};
///
/// let mut store = TermStore::new();
/// let x = store.var(Index::ZERO);
/// let identity = store.abs(x);
/// let one = Dimensions::new(Width::new(1), Height::new(1));
/// let greymap = frame(&store, identity, Framing::fit(one))?;
///
/// let encoding = GreymapEncoding::of(PictureFormat::PlainPgm).expect("holds greys");
/// let mut file = Vec::new();
/// encoding.write(&greymap, &mut file)?;
/// assert_eq!(file, b"P2\n1 1\n255\n142\n");
/// // A portable bitmap holds black and white alone.
/// assert_eq!(GreymapEncoding::of(PictureFormat::Pbm), None);
/// # Ok::<(), lambda_diagram::Error>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum GreymapEncoding {
    /// A raw portable greymap, as [`pgm::write_raw_with`] writes it.
    Pgm {
        /// The colour of the lines.
        polarity: Polarity,
    },
    /// A plain portable greymap, as [`pgm::write_plain_with`] writes it.
    PlainPgm {
        /// The colour of the lines.
        polarity: Polarity,
    },
    /// An eight-bit PNG image, as [`png::write_greymap_with`] writes it.
    Png {
        /// The colour of the lines.
        polarity: Polarity,
        /// How hard the image is compressed.
        compression: Compression,
    },
}

impl GreymapEncoding {
    /// `format` with the defaults of its options, or `None` if the format
    /// holds no greys.
    #[must_use]
    pub const fn of(format: PictureFormat) -> Option<Self> {
        let polarity = Polarity::LightOnDark;
        match format {
            PictureFormat::Pgm => Some(Self::Pgm { polarity }),
            PictureFormat::PlainPgm => Some(Self::PlainPgm { polarity }),
            PictureFormat::Png => Some(Self::Png { polarity, compression: Compression::Small }),
            PictureFormat::Pbm
            | PictureFormat::PlainPbm
            | PictureFormat::Bmp
            | PictureFormat::Svg
            | PictureFormat::Blocks
            | PictureFormat::Ascii => None,
        }
    }

    /// The format the greymap is written in.
    #[must_use]
    pub const fn format(self) -> PictureFormat {
        match self {
            Self::Pgm { .. } => PictureFormat::Pgm,
            Self::PlainPgm { .. } => PictureFormat::PlainPgm,
            Self::Png { .. } => PictureFormat::Png,
        }
    }

    /// The colour of the lines.
    #[must_use]
    pub const fn polarity(self) -> Polarity {
        match self {
            Self::Pgm { polarity } | Self::PlainPgm { polarity } | Self::Png { polarity, .. } => {
                polarity
            }
        }
    }

    /// The same encoding with the lines in the colour `polarity` says.
    #[must_use]
    pub const fn with_polarity(self, polarity: Polarity) -> Self {
        match self {
            Self::Pgm { .. } => Self::Pgm { polarity },
            Self::PlainPgm { .. } => Self::PlainPgm { polarity },
            Self::Png { compression, .. } => Self::Png { polarity, compression },
        }
    }

    /// The same encoding compressed as `compression` says, or `None` if
    /// the format has no such choice, which is so for all but PNG.
    #[must_use]
    pub const fn with_compression(self, compression: Compression) -> Option<Self> {
        match self {
            Self::Png { polarity, .. } => Some(Self::Png { polarity, compression }),
            Self::Pgm { .. } | Self::PlainPgm { .. } => None,
        }
    }

    /// Checks that the format can hold a greymap of `dimensions`.
    ///
    /// # Errors
    ///
    /// Fails as [`RasterFormat::check`] does at the original size.
    pub fn check(self, dimensions: Dimensions) -> Result<(), ExportError> {
        let format = match self {
            Self::Pgm { .. } => RasterFormat::Pgm,
            Self::PlainPgm { .. } => RasterFormat::PlainPgm,
            Self::Png { .. } => RasterFormat::Png,
        };
        format.check(dimensions, Scale::ONE).map(|_| ())
    }

    /// Writes `greymap` to `writer` as the encoding says.
    ///
    /// # Errors
    ///
    /// Fails, before writing anything, if the format cannot hold the
    /// greymap. Fails if `writer` does.
    pub fn write(self, greymap: &Greymap, writer: impl Write) -> Result<(), ExportError> {
        match self {
            Self::Pgm { polarity } => pgm::write_raw_with(greymap, polarity, writer)?,
            Self::PlainPgm { polarity } => pgm::write_plain_with(greymap, polarity, writer)?,
            Self::Png { polarity, compression } => {
                png::write_greymap_with(greymap, polarity, compression, writer)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::*;
    use crate::bitmap::PixelLimit;
    use crate::geometry::{Column, Row};
    use crate::greymap::Grey;
    use crate::testing::{FailingWriter, dimensions};

    fn sample() -> Greymap {
        let mut greymap = Greymap::new(dimensions(3, 2), PixelLimit::DEFAULT).unwrap();
        greymap.set(Column::new(1), Row::new(0), Grey::new(200));
        greymap.set(Column::new(2), Row::new(1), Grey::FULL);
        greymap
    }

    fn written(encoding: GreymapEncoding, greymap: &Greymap) -> Vec<u8> {
        let mut file = Vec::new();
        encoding.write(greymap, &mut file).unwrap();
        file
    }

    #[test]
    fn the_formats_that_hold_greys_are_encodings_with_the_defaults_of_their_options() {
        let takers: Vec<PictureFormat> = PictureFormat::ALL
            .into_iter()
            .filter(|&format| GreymapEncoding::of(format).is_some())
            .collect();
        assert_eq!(takers, [PictureFormat::Pgm, PictureFormat::PlainPgm, PictureFormat::Png]);
        for format in takers {
            let encoding = GreymapEncoding::of(format).unwrap();
            assert_eq!(encoding.format(), format);
            assert_eq!(encoding.polarity(), Polarity::LightOnDark);
            let dark = encoding.with_polarity(Polarity::DarkOnLight);
            assert_eq!((dark.format(), dark.polarity()), (format, Polarity::DarkOnLight));
            let fast = encoding.with_compression(Compression::Fast);
            assert_eq!(fast.is_some(), format == PictureFormat::Png, "{format}");
        }
    }

    #[test]
    fn an_encoding_writes_what_the_module_of_its_format_writes() {
        let greymap = sample();
        let polarity = Polarity::DarkOnLight;
        let module = |write: &dyn Fn(&mut Vec<u8>)| {
            let mut file = Vec::new();
            write(&mut file);
            file
        };
        assert_eq!(
            written(GreymapEncoding::Pgm { polarity }, &greymap),
            module(&|file| pgm::write_raw_with(&greymap, polarity, file).unwrap())
        );
        assert_eq!(
            written(GreymapEncoding::PlainPgm { polarity }, &greymap),
            module(&|file| pgm::write_plain_with(&greymap, polarity, file).unwrap())
        );
        for compression in Compression::ALL {
            assert_eq!(
                written(GreymapEncoding::Png { polarity, compression }, &greymap),
                module(
                    &|file| png::write_greymap_with(&greymap, polarity, compression, file).unwrap()
                )
            );
        }
    }

    #[test]
    fn the_check_is_that_of_the_format() {
        let pgm = GreymapEncoding::of(PictureFormat::Pgm).unwrap();
        let png = GreymapEncoding::of(PictureFormat::Png).unwrap();
        assert!(pgm.check(dimensions(0, 4)).is_ok());
        assert!(pgm.check(dimensions(u32::MAX, u32::MAX)).is_ok());
        assert!(matches!(
            png.check(dimensions(0, 4)),
            Err(ExportError::EmptyImage { format: RasterFormat::Png, .. })
        ));
        let long = dimensions(1, 1 << 31);
        assert!(matches!(
            png.check(long),
            Err(ExportError::TooLargeForFormat { format: RasterFormat::Png, dimensions, .. })
                if dimensions == long
        ));
        assert!(png.check(dimensions(1, (1 << 31) - 1)).is_ok());
    }

    #[test]
    fn a_failing_writer_is_reported_by_every_encoding() {
        for format in PictureFormat::ALL {
            let Some(encoding) = GreymapEncoding::of(format) else { continue };
            let error = encoding.write(&sample(), FailingWriter::after(2)).unwrap_err();
            assert!(
                matches!(&error, ExportError::Io(inner) if inner.kind() == io::ErrorKind::StorageFull),
                "{format}: {error}"
            );
        }
    }
}
