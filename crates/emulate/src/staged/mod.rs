//! Staged evaluation: a forward pass as a sequence of component
//! applications, each a closed term of the library applied to the values
//! the step before made and reduced to its normal form before the next
//! begins.
//!
//! A [`Runner`] holds one [`Normalizer`](lambda_reduce::Normalizer) and a
//! [`Policy`] for every kind of [`Step`]:
//!
//! * [`Policy::Compare`] reduces every step of the kind and compares its
//!   normal form with the native result: where every kind starts;
//! * [`Policy::Sample`] computes the kind natively and reduces and
//!   compares one step in so many, drawn: for a kind that has agreed long
//!   enough;
//! * [`Policy::Lambda`] reduces every step and computes nothing natively:
//!   the pass in lambda calculus alone;
//! * [`Policy::Native`] never reduces.
//!
//! Every reduced step has a store of its own ([`StepStore`]): its
//! component is copied in from the library's store, applied to the
//! canonical terms of its inputs, reduced, read back to plain values, and
//! the store dropped; the next step is built from those values. So the
//! memory of a run's terms is that of its largest step, however long the
//! run.
//!
//! A kind whose component has no term yet runs natively whatever its
//! policy, and the [`Report`] says so. A disagreement stops the run with
//! the step's application, a closed term, kept with its store
//! ([`StepDisagreement`]). Every run ends with the report: for every kind,
//! the steps run, reduced and compared, the disagreements, the scalar
//! operations, the beta-steps, the largest store and the time; what was
//! not reduced, ranked by its share of the operations; and the cost of
//! the reduced products by shape.
//!
//! Three passes are staged so far:
//!
//! * the library's own transformers ([`demonstration::forward`]), whose
//!   every step has a term;
//! * the integer definition of a released model ([`IntegerTermSteps`] as
//!   the [`Steps`](crate::integer::Steps) of an
//!   [`IntegerForward`](crate::integer::IntegerForward)), whose products
//!   of matrices and vectors are the library's `integer_matrix_apply`;
//! * the float definition ([`FloatTermSteps`] as the
//!   [`FloatSteps`](crate::float::FloatSteps) of a
//!   [`FloatForward`](crate::float::FloatForward)), whose products are
//!   `float_matrix_apply` in binary32, equal to the float pass bit for
//!   bit.
//!
//! Around either of the last two, the prompt is encoded and every token
//! decoded by the library's tokenizer as terms ([`TokenSteps`]), and the
//! integer pass's next token is chosen by the library's sampler
//! ([`SampleSteps`]). The other steps of the passes have no term yet.
//!
//! Every step writes an entry into the runner's [journal](crate::journal):
//! a step states its application as a [`Recipe`], the library's
//! components by name applied to the model's weights by reference and to
//! its inputs as values, whatever its policy, so that a step computed
//! natively can be rebuilt as a term and reduced afterwards.

pub mod demonstration;
mod error;
mod float;
mod integer;
mod policy;
mod recipe;
mod report;
mod runner;
mod sample;
mod step;
#[cfg(test)]
mod tests;
mod text;

pub use self::error::{SavedApplication, StagedError, StepDisagreement};
pub use self::float::FloatTermSteps;
pub use self::integer::IntegerTermSteps;
pub use self::policy::{Policies, Policy, UnknownPolicy};
pub use self::recipe::{Part, Recipe};
pub use self::report::{ProductShape, Report, ShapeCost, StepReport, Work};
pub use self::runner::{RunOptions, Runner, StepStore};
pub use self::sample::{SampleSteps, Sampling};
pub use self::step::Step;
pub use self::text::TokenSteps;
