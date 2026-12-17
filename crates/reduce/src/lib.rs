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
//!
//! ```
//! use lambda_reduce::{Fuel, ReadBackLimit, Reducer, Stepper, Strategy, normalize};
//! use lambda_syntax::named;
//! use lambda_term::TermStore;
//!
//! let mut store = TermStore::new();
//! let plus = "λm n f x. m f (n f x)";
//! let two = "λf x. f (f x)";
//! let sum = named::parse(&format!("({plus}) ({two}) ({two})"), &mut store).unwrap();
//! let four = named::parse("λf x. f (f (f (f x)))", &mut store).unwrap();
//!
//! let machine = normalize(&mut store, sum, Fuel::DEFAULT, ReadBackLimit::DEFAULT).unwrap();
//! assert_eq!(machine.finished(), Some(four));
//! let stepper = Stepper::new(Strategy::NormalOrder).reduce(&mut store, sum, Fuel::DEFAULT);
//! assert_eq!(stepper.unwrap().finished(), Some(four));
//! ```
//!
//! A run ends in one of three ways. It finishes, with the term the
//! strategy stops at; it runs out of fuel, and hands back what it can be
//! continued from ([`Outcome::OutOfFuel`]); or the term reaches a limit
//! of the engine, which is an [`Error`]: an index past
//! [`Index::MAX`](lambda_term::Index::MAX) for the stepper, more binders or
//! instructions than the machine numbers. Running out of memory is none of
//! these, and panics like any failed allocation.

mod error;
pub mod fuel;
pub mod machine;
pub mod reduction;
pub mod specification;
pub mod stepper;

pub use error::Error;
pub use fuel::Fuel;
pub use machine::{
    BindingKind, Bindings, CollectionPolicy, CompactionMetrics, CompactionPolicy, Contractor,
    CopiedValues, DEFAULT_NODE_LIMIT, DecodingMemory, EnteringMetrics, Machine, MachineError,
    MachineMetrics, MachineOptions, Normalizer, ReadBackLimit, Reduct, RootId, Session,
    SessionError, SessionForm, SessionOptions, SessionSize, SharedForm, SharedFormOptions,
    TooManyNodes, normalize, normalize_with, shared_form_after, shared_form_after_with,
};
pub use reduction::{BetaSteps, Outcome, Reducer, Reduction};
pub use stepper::{Step, StepError, StepErrorKind, Stepper, StepperMetrics, Strategy};

/// The README's examples, compiled and run as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
