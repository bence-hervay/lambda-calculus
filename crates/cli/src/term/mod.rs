//! Terms as the command line gives and takes them.
//!
//! Every subcommand that works on a term reads it the same way
//! ([`InputArguments`]) and every one that prints a term writes it the same
//! way ([`OutputArguments`]), in any [`TermFormat`]. All calls into the
//! parsers, decoders and printers of `lambda-syntax` are made here, so a
//! change to their signatures is a change to this module alone.
//!
//! | file           | what it does                                                 |
//! |----------------|--------------------------------------------------------------|
//! | `format.rs`    | the formats and their names                                  |
//! | `free.rs`      | the free variables a term may use, by name or by number      |
//! | `workspace.rs` | the store a command works in, with or without the library    |
//! | `read.rs`      | from an argument, a file or standard input to a term         |
//! | `write.rs`     | from a term to text or bits, within the limits               |
//! | `size.rs`      | how large a term is in each format, without writing it       |

mod format;
mod free;
mod read;
mod size;
mod workspace;
mod write;

pub use self::format::TermFormat;
pub use self::free::FreeVariables;
pub use self::read::{InputArguments, Loaded};
pub use self::size::{format_sizes, text_length_value};
pub use self::workspace::Workspace;
pub use self::write::{DEFAULT_BIT_LIMIT, DEFAULT_TEXT_LIMIT, Notation, OutputArguments};
