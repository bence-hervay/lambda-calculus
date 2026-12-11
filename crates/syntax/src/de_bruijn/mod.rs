//! Nameless notation with de Bruijn indices: `λ λ 1 (1 0)`.
//!
//! ```text
//! term        := application | abstraction
//! abstraction := ("λ" | "\") "."? term
//! application := atom+ abstraction?
//! atom        := INDEX | "(" term ")"
//! ```
//!
//! Both conventions for the innermost binder are in use, so every entry point
//! takes an explicit [`IndexBase`].

mod parse;
mod print;
#[cfg(test)]
mod tests;

pub use self::parse::{ParseOptions, parse, parse_with};
#[cfg(test)]
pub(crate) use self::print::NamelessNotation;
pub use self::print::{
    PrintOptions, print, print_with, print_within, print_within_with, printed_length,
    printed_length_with, write, write_with,
};

/// The number written for a variable bound by the innermost lambda.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum IndexBase {
    /// The innermost binder is `0`, as in most implementations.
    #[default]
    Zero,
    /// The innermost binder is `1`, as in de Bruijn's paper and in binary
    /// lambda calculus.
    One,
}

impl IndexBase {
    /// The number written for the innermost binder.
    #[must_use]
    pub const fn offset(self) -> u32 {
        match self {
            Self::Zero => 0,
            Self::One => 1,
        }
    }
}
