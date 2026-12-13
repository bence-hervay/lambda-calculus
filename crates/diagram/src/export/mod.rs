//! Writing pictures to files.
//!
//! | module   | format                               | drawn from   |
//! |----------|--------------------------------------|--------------|
//! | [`pbm`]  | portable bitmap, raw and plain       | a bitmap     |
//! | [`bmp`]  | Windows bitmap, one bit per pixel    | a bitmap     |
//! | [`pgm`]  | portable greymap, raw and plain      | a greymap    |
//! | [`png`]  | PNG, one bit or eight bits per pixel | a bitmap or a greymap |
//! | [`svg`]  | scalable vector graphics             | the segments |
//! | [`text`] | block characters and ASCII art       | a bitmap     |
//!
//! Every function writes to any [`std::io::Write`]. Each comes as a pair:
//! `write(picture, writer)` uses the defaults, white lines on black at the
//! original size, and `write_with(picture, options, writer)` takes
//! [`ExportOptions`]. A greymap is already the size it is shown at, so
//! its writers take a [`Polarity`] alone.
//!
//! # A format chosen while the program runs
//!
//! [`PictureFormat`] names every format above. A [`GreymapEncoding`] is
//! one of those that hold greys together with its options, and writes a
//! greymap. A [`BitmapEncoding`] is one
//! of those made from a bitmap together with its options, and writes a
//! bitmap by calling the module of its format. The whole way from a term to
//! a file in any format, SVG included, is [`render`](crate::render()).
//!
//! # Colours
//!
//! A bitmap only knows which pixels are lit. The formats that have colours
//! take a [`Polarity`] that says what lit means, and write nothing but pure
//! black and pure white.
//!
//! # Scale
//!
//! The three raster formats, which [`RasterFormat`] names, can write the
//! picture enlarged: every pixel becomes a rectangle of
//! [`scale`](ExportOptions::scale) pixels, a square unless the scale
//! differs across and down. The enlarged picture is
//! never held in memory. Rows are widened one at a time and handed to the
//! file in blocks of at most 64 KiB, so the memory an export needs besides
//! the bitmap is one enlarged row and one block, to which [`png`] adds two
//! blocks and its compressor; and the file is, byte for byte, the file of
//! [`Bitmap::upscaled`](crate::Bitmap::upscaled).
//!
//! # Limits
//!
//! What a format cannot hold is refused by [`RasterFormat::check`] before
//! the first byte is written, with an [`ExportError`] that says what was
//! asked for.

pub mod bmp;
mod encoding;
mod error;
mod format;
mod grey_rows;
mod greymap_encoding;
mod options;
pub mod pbm;
pub mod pgm;
pub mod png;
mod polarity;
mod rows;
pub mod svg;
pub mod text;

pub use self::encoding::BitmapEncoding;
pub use self::error::ExportError;
pub use self::format::{PictureFormat, RasterFormat, ScaledDimensions};
pub use self::greymap_encoding::GreymapEncoding;
pub use self::options::ExportOptions;
pub use self::polarity::{Polarity, Shade};
