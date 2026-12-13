//! Vocabulary files: a vocabulary as text, read and written.
//!
//! A file has the layout of every definition file of the library
//! ([`entries`](lambda_syntax::entries)): `--` starts a comment, blank
//! lines and comment lines stand anywhere, and each entry is one line that
//! starts in the first column.
//!
//! ```text
//! -- llama2.c's way: characters, falling back to bytes, and no shortcut.
//! vocabulary characters never
//! special 0 "<unk>"
//! special 1 "\n<s>\n"
//! byte 3 0x00                  -- the token byte 0 falls back to
//! text 259 12 " t"             -- a token, its rank, its bytes
//! ```
//!
//! * The first entry is `vocabulary START SHORTCUT PAIRS`, with a
//!   [`Start`](super::Start), a [`Shortcut`](super::Shortcut) and
//!   [`Pairs`](super::Pairs) by name. `PAIRS` may be left out, and is then
//!   `splits`.
//! * Every other entry is a token, numbered in order from 0: `special
//!   NUMBER STRING`, `byte NUMBER 0xHH` with two hexadecimal digits, or
//!   `text NUMBER RANK STRING`; or, where the pairs are `listed`, a merge,
//!   `merge LEFT RIGHT` with the numbers of two tokens, the merges in the
//!   order of the list. A number and a rank are decimal and fit 32 bits.
//! * A string stands between double quotes and is the UTF-8 of its
//!   characters, with the escapes `\\`, `\"`, `\n`, `\t`, `\r` and `\xHH`
//!   for any byte. A `--` inside a string belongs to the string.
//!
//! [`read`] checks every line and then the [`Vocabulary`](super::Vocabulary)
//! the lines make, and reports a problem as a [`FileError`] at its place
//! in the file. [`write`](fn@write) writes what [`read`] reads back: a byte that is
//! no part of a character, and a control character, as `\xHH`.

mod error;
mod read;
mod write;

pub use self::error::{Field, FileError, FileErrorKind};
pub use self::read::read;
pub use self::write::{text, write};
