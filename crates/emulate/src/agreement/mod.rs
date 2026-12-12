//! How closely another form of a model follows its float form.
//!
//! [`written_sequences`] has the float model write text of its own (no
//! dataset is needed), and [`teacher_forced`] feeds that text to the float
//! model and to an integer one alike and compares, at every position,
//! which token each scores highest and how far apart their distributions
//! are.

mod measure;
mod text;

pub use self::measure::{Agreement, teacher_forced};
pub use self::text::written_sequences;
