//! The coordinate system of a picture and the lines drawn in it.
//!
//! A picture is a grid of pixels. A [`Column`] counts pixels from the left
//! edge and a [`Row`] counts them from the top, both starting at zero; a
//! [`Width`] and a [`Height`] say how many there are, and a [`Position`] is
//! one pixel. They are distinct types, so a row can never be passed where a
//! column is expected.
//!
//! Everything a diagram draws is a [`Line`]: one pixel wide, horizontal or
//! vertical (its [`Orientation`]), with both of its end pixels included. A
//! [`Scale`] is the whole factor by which a picture is enlarged, and a
//! [`ScaleRatio`] a fraction by which it is drawn smaller or larger.
//!
//! Nothing here knows about lambda terms.

mod coordinate;
mod dimensions;
mod line;
mod picture_size;
mod ratio;
mod scale;

pub use self::coordinate::{Column, Position, Row};
pub use self::dimensions::{Dimensions, Height, Width};
pub use self::line::{Line, Orientation};
pub use self::picture_size::PictureSize;
pub use self::ratio::{InvalidScaleRatio, ScaleRatio};
pub use self::scale::Scale;
