//! Positions in source text.
//!
//! A [`Span`] is a range of bytes, which is what parsers work with. A
//! [`Location`], with its [`LineNumber`] and [`ColumnNumber`], is what
//! people read, and [`Span::excerpt`] shows the line itself.
//!
//! Lines and columns are counted from one and have types of their own, so
//! that neither is taken for the other, for a byte offset or for a count
//! that starts at zero. Each has a `new` that panics on zero, for a number
//! written down in a program, and a `try_new` for one that was read
//! somewhere.

mod column;
mod excerpt;
mod line;
mod location;
mod span;

pub use self::column::ColumnNumber;
pub use self::line::LineNumber;
pub use self::location::Location;
pub use self::span::Span;
