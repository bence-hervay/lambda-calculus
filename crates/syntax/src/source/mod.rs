//! Positions in source text.
//!
//! A [`Span`] is a range of bytes, which is what parsers work with. A
//! [`Location`] and a [`LineNumber`] are what people read, and
//! [`Span::excerpt`] shows the line itself.

mod excerpt;
mod line;
mod location;
mod span;

pub use self::line::LineNumber;
pub use self::location::Location;
pub use self::span::Span;
