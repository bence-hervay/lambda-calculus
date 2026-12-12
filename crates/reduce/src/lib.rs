//! Beta-reduction of lambda terms.
//!
//! Three engines implement the same relation, each checked against the one
//! before it:
//!
//! | engine            | works on   | purpose                                          |
//! |-------------------|------------|--------------------------------------------------|
//! | [`specification`] | `TermTree` | the textbook definition; the meaning of correct  |
//! | [`stepper`]       | the store  | one beta-step at a time, every term observable   |
//! | [`machine`]       | the store  | fast normalisation with sharing                  |
//!
//! [`Stepper`] and the machine's [`Normalizer`] implement [`Reducer`], so
//! tests, measurements and benchmarks can treat them alike.

pub mod fuel;
pub mod machine;
pub mod reduction;
pub mod specification;
pub mod stepper;

pub use fuel::Fuel;
pub use machine::{
    CollectionPolicy, Machine, MachineConfig, MachineMetrics, Normalizer, normalize,
};
pub use reduction::{BetaSteps, Outcome, Reducer, Reduction};
pub use stepper::{Step, Stepper, StepperMetrics, Strategy};
