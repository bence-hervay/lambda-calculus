//! The components of a `BitNet` b1.58 step in floating point. Each is a
//! term of the library and a native definition written against an
//! [`Evaluator`](crate::evaluation::Evaluator) of the components below it,
//! so that a staged run can compute any of them natively, reduce it,
//! compare the two, or descend into it. Their children are the float
//! family's [components](crate::components::float::components).
//!
//! | level  | components |
//! |--------|------------|
//! | vector | [`RotateHalves`] (of [`Turn`](crate::components::float::components::Turn)) |
//!
//! [`RotateHalves`] is written for no model in particular, on the float
//! family's operations alone, so that the day a second model turns its
//! heads by halves it moves into that family, renamed, and nothing else.

mod rotate;

pub use self::rotate::RotateHalves;
