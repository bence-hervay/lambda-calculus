//! Nameless notation with de Bruijn indices: `λ λ 1 (1 0)`.
//!
//! ```text
//! term        := application | abstraction
//! abstraction := ("λ" | "\") "."? term
//! application := atom+ abstraction?
//! atom        := INDEX | "(" term ")"
//! ```
//!
//! Both conventions for the innermost binder are in use, and which of them a
//! text follows is part of what format the text is in, not a preference. No
//! base is therefore the default: the plain entry points take an
//! [`IndexBase`] as a required argument, and the options of the `_with`
//! forms carry one and have no `Default`.
//!
//! # How long a text is
//!
//! A variable is written as its index, which is the same wherever the
//! subterm around it stands. The length of a text is therefore a function
//! of the term as it is stored, and [`printed_length`] is a plain number
//! that costs one visit to every distinct subterm. The
//! [named notation](crate::named) cannot offer that: there a length takes a
//! limit and may come back as a lower bound.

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
///
/// Each base has a [name](Self::name), which is that number, `0` or `1`: it
/// is what `Display` writes and `FromStr` reads. Neither is the default:
/// the base says which of two formats a text is in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IndexBase {
    /// The innermost binder is `0`, as in most implementations.
    Zero,
    /// The innermost binder is `1`, as in de Bruijn's paper and in binary
    /// lambda calculus.
    One,
}

lambda_term::option::named_option! {
    IndexBase: "index base" {
        Zero => "0",
        One => "1",
    }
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
