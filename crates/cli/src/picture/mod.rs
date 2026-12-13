//! Pictures of terms as the command line asks for them.
//!
//! Making a picture and writing it is the work of `lambda-diagram`: a
//! [`Layouter`] makes the [`Picture`] of a term as a [`Rendering`] says,
//! in any [`PictureFormat`]. What is left here is the command line: the
//! options the subcommands that draw (`diagram`, `frames`,
//! `library draw`) share, the rendering those options ask for, and the
//! format that the name of a file stands for. The names of
//! `lambda-diagram` that the commands use are re-exported here.
//!
//! | file           | what it does                                              |
//! |----------------|-----------------------------------------------------------|
//! | `arguments.rs` | the options of a picture, and the rendering they ask for  |
//! | `frame.rs`     | the options of a picture drawn into a frame               |
//! | `file_name.rs` | the format a file name stands for                         |

mod arguments;
mod file_name;
mod frame;

pub use lambda_diagram::{Dimensions, Extent, Layouter, Picture, PictureFormat, Rendering, Style};

pub use self::arguments::PictureArguments;
pub use self::file_name::format_of_path;
pub use self::frame::{FrameArguments, with_frame};
