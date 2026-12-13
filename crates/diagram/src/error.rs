//! Everything that can go wrong between a term and a file.

use std::fmt;

use crate::bitmap::BitmapError;
use crate::export::ExportError;
use crate::frame::FrameError;
use crate::layout::LayoutError;

/// The error of any stage of the crate: laying a term out, drawing it, or
/// writing the picture to a file.
///
/// Every stage has an error type of its own, which says precisely what that
/// stage can refuse. This type is for code that runs several stages in a
/// row and wants to use `?` throughout.
#[derive(Debug)]
pub enum Error {
    /// The term has no diagram within the limits.
    Layout(LayoutError),
    /// The picture could not be made a bitmap.
    Bitmap(BitmapError),
    /// The picture could not be drawn into a frame.
    Frame(FrameError),
    /// The picture could not be written.
    Export(ExportError),
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Layout(error) => error.fmt(formatter),
            Self::Bitmap(error) => error.fmt(formatter),
            Self::Frame(error) => error.fmt(formatter),
            Self::Export(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Layout(_) | Self::Bitmap(_) | Self::Frame(_) => None,
            Self::Export(error) => error.source(),
        }
    }
}

impl From<LayoutError> for Error {
    fn from(error: LayoutError) -> Self {
        Self::Layout(error)
    }
}

impl From<BitmapError> for Error {
    fn from(error: BitmapError) -> Self {
        Self::Bitmap(error)
    }
}

impl From<FrameError> for Error {
    fn from(error: FrameError) -> Self {
        Self::Frame(error)
    }
}

impl From<ExportError> for Error {
    fn from(error: ExportError) -> Self {
        Self::Export(error)
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Self::Export(ExportError::Io(error))
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;
    use std::io;

    use lambda_term::{Index, TermStore};

    use super::*;
    use crate::bitmap::PixelLimit;
    use crate::export::RasterFormat;
    use crate::geometry::{Dimensions, Height, Width};
    use crate::layout::{Extent, SegmentLimit};

    #[test]
    fn every_stage_error_converts_and_keeps_its_message() {
        let term = TermStore::new().var(Index::ZERO);
        let extent = Extent { width: 3, height: 3, segments: 1 };
        let layout =
            LayoutError::TooManySegments { term, extent, limit: SegmentLimit::segments(0) };
        let error = Error::from(layout);
        assert!(matches!(error, Error::Layout(inner) if inner == layout));
        assert_eq!(error.to_string(), layout.to_string());
        assert!(error.source().is_none());

        let dimensions = Dimensions::new(Width::new(10), Height::new(10));
        let bitmap = BitmapError::TooManyPixels { dimensions, limit: PixelLimit::pixels(99) };
        let error = Error::from(bitmap);
        assert!(matches!(error, Error::Bitmap(inner) if inner == bitmap));
        assert_eq!(error.to_string(), bitmap.to_string());

        let empty = Dimensions::default();
        let export = ExportError::EmptyImage { format: RasterFormat::Png, dimensions: empty };
        let message = export.to_string();
        let error = Error::from(export);
        assert!(matches!(error, Error::Export(ExportError::EmptyImage { .. })));
        assert_eq!(error.to_string(), message);
    }

    #[test]
    fn an_input_output_error_is_an_export_error_and_stays_the_source() {
        let error = Error::from(io::Error::from(io::ErrorKind::StorageFull));
        assert!(matches!(&error, Error::Export(ExportError::Io(inner))
            if inner.kind() == io::ErrorKind::StorageFull));
        let source = error.source().expect("the input/output error");
        assert_eq!(source.to_string(), io::Error::from(io::ErrorKind::StorageFull).to_string());
    }
}
