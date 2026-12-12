//! The usual notation with variable names: `λf x. f (f x)`.
//!
//! ```text
//! term        := application | abstraction
//! abstraction := ("λ" | "\") NAME+ "." term
//! application := atom+ abstraction?
//! atom        := NAME | "(" term ")"
//! ```
//!
//! An abstraction extends as far to the right as possible and application
//! associates to the left. Comments run from `--` to the end of the line.
//!
//! # How long a text is
//!
//! A printed binder is named by how deeply it is nested, and names grow:
//! `z` is followed by `a1`. The same subterm, stored once, therefore prints
//! longer where it stands deeper, and the length of a text is not a
//! function of the term as it is stored. So [`printed_length`] takes the
//! [`TextLimit`](crate::TextLimit) the length is wanted for and answers with
//! a [`TextLength`](crate::TextLength): exact for a text within the limit,
//! and exact or a lower bound for a longer one, whichever is cheap. The
//! other two formats write a variable as its index and report plain numbers.

mod names;
mod parse;
mod print;
mod scope;
#[cfg(test)]
mod tests;

pub use self::names::default_name;
pub use self::parse::{Definitions, NoDefinitions, ParseOptions, parse, parse_with};
#[cfg(test)]
pub(crate) use self::print::NamedNotation;
pub use self::print::{
    Bounded, PrintOptions, bounded, bounded_with, print, print_with, print_within,
    print_within_with, printed_length, printed_length_with, write, write_with,
};
pub use crate::text::lexer::is_name;
