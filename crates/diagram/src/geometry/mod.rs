//! The coordinate system of a picture and the lines drawn in it.
//!
//! A picture is a grid of pixels. A [`Column`] counts pixels from the left
//! edge and a [`Row`] counts them from the top, both starting at zero; a
//! [`Width`] and a [`Height`] say how many there are. The four are distinct
//! types, so a row can never be passed where a column is expected.
//!
//! Everything a diagram draws is a [`Line`]: one pixel wide, horizontal or
//! vertical, with both of its end pixels included. A [`Segment`] is a line
//! together with what it depicts: its [`Role`] in the picture and the node of
//! the term it was drawn for.

mod coordinate;
mod dimensions;
mod line;
mod segment;

pub use self::coordinate::{Column, Row};
pub use self::dimensions::{Dimensions, Height, Width};
pub use self::line::Line;
pub use self::segment::{Role, Segment};
