//! How closely another form of a model follows its float form.
//!
//! [`written_sequences`] has the float model write text of its own (no
//! dataset is needed), and [`teacher_forced`] feeds that text to the float
//! model and to an integer one alike and compares, at every position,
//! which token each scores highest and how far apart their distributions
//! are. A [`Comparer`] does the same for scores computed elsewhere, such
//! as a float pass run once for many integer forms.

mod measure;
#[cfg(test)]
mod tests;
mod text;

pub use self::measure::{Agreement, Comparer, TOP, teacher_forced};
pub use self::text::written_sequences;
