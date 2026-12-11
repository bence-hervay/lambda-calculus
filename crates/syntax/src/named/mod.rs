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
pub use crate::lexer::is_name;
