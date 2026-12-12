//! The formats a picture can be written in, by name.
//!
//! | file         | what it names                                             |
//! |--------------|-----------------------------------------------------------|
//! | `picture.rs` | every format: [`PictureFormat`]                           |
//! | `raster.rs`  | those that store pixels, and what each can hold: [`RasterFormat`] |
//!
//! Both enums are [named options](lambda_term::option). A format with the
//! options it takes is a [`BitmapEncoding`](super::BitmapEncoding) or a
//! [`Rendering`](crate::Rendering).

mod picture;
mod raster;

pub use self::picture::PictureFormat;
pub(super) use self::raster::{BMP_HEADER_BYTES, bmp_row_bytes};
pub use self::raster::{RasterFormat, ScaledDimensions};
