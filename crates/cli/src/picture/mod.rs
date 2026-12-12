//! Pictures of terms as the command line asks for them.
//!
//! The subcommands that draw (`diagram`, `frames`, `library draw`) share
//! the options of a picture ([`PictureArguments`]) and one way of turning
//! a term into a file ([`Painter`]). All calls into `lambda-diagram` are
//! made here.
//!
//! | file           | what it does                                              |
//! |----------------|-----------------------------------------------------------|
//! | `format.rs`    | the picture formats, their names and file extensions      |
//! | `arguments.rs` | the options of a picture, and which of them a format takes |
//! | `painter.rs`   | from a term to the bytes of a picture                     |

mod arguments;
mod format;
mod painter;

pub use lambda_diagram::{Dimensions, Extent, Style};

pub use self::arguments::{BitmapFile, PictureArguments, Rendering};
pub use self::format::PictureFormat;
pub use self::painter::{Canvas, Painter, Picture, extent};
