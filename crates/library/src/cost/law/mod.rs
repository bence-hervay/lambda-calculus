//! Laws: how the cost of a component grows, stated so that tests can hold
//! it to them.
//!
//! Costs are exact counts, so a law can be exact where the growth is. On
//! inputs of a regular [`Pattern`] (all ones, a power of two) the
//! beta-steps of most components are an exact polynomial in the size `k`,
//! found by taking differences until they vanish: no curve is fitted and
//! nothing is rounded.
//!
//! # Three kinds, kept apart
//!
//! * A [`Growth`] law states a **shape**: the degree of the polynomial and
//!   a band of whole numbers for its leading coefficient, an order between
//!   patterns, or, for a cost that grows like a polynomial without being
//!   one, two multiples of a power of `k` that bound it. It holds whatever
//!   the machine does internally and is never adjusted to it; when one
//!   fails, something got slower or keeps more.
//! * A [`ClosedForm`] is the **exact count** behind a law, in every unit
//!   the machine counts: `22k + 17` beta-steps, `54k + 49` instructions. It
//!   moves when the machine does, so the closed forms of the standard
//!   library live in one regenerated table, below, and not in tests.
//! * A [`SharingPair`] pins what the machine does **not** share: two forms
//!   of one computation, the one against a rule of writing components
//!   dearer by a stated gap. It is meant to fail on the day the machine
//!   learns to share the work.
//!
//! A group states laws of growth and sharing pairs, each a [`Law`] of its
//! [`LawKind`]; the closed forms are measured from the laws of growth.
//!
//! # Declaring a law
//!
//! A law is a value: a name, a [`Workload`] that builds the term for an
//! input, the patterns and sizes of the inputs, the [`Unit`] it counts in,
//! the machine it runs on, and the [`Shape`].
//!
//! ```
//! use lambda_library::StandardLibrary;
//! use lambda_library::cost::law::{
//!     Growth, LawFailureKind, Pattern, Seed, Shape, Unit, Workload,
//! };
//! use lambda_reduce::{Fuel, MachineOptions};
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! // Comparing a number of k bits with itself takes a fixed number of
//! // beta-steps per bit, whatever the bits are.
//! let law = Growth {
//!     name: "binary_compare x x".into(),
//!     workload: Workload::diagonal(components.natural.binary.compare()),
//!     patterns: vec![Pattern::Ones, Pattern::Power, Pattern::Random(Seed(1))],
//!     sizes: 2..=24,
//!     unit: Unit::BetaSteps,
//!     machine: MachineOptions::DEFAULT,
//!     shape: Shape::Polynomial { degree: 1, leading: 8..=16 },
//! };
//! law.check(&mut library, Fuel::steps(100_000))?;
//!
//! // Claimed to be quadratic, it is not, and the failure says what it is.
//! let wrong = Growth { shape: Shape::Polynomial { degree: 2, leading: 1..=20 }, ..law };
//! let failure = wrong.check(&mut library, Fuel::steps(100_000)).unwrap_err();
//! assert!(matches!(failure.kind, LawFailureKind::Degree { expected: 2, .. }));
//! # Ok::<(), lambda_library::cost::law::LawFailure>(())
//! ```
//!
//! Most laws count the work in beta-steps, on the default machine. A law of
//! memory counts [peak survivors](Unit::PeakSurvivors) instead, on a
//! machine that collects at its sizes: the default one collects nothing
//! below a million objects, and sees no memory at all in a small run. The
//! machine looks only when it collects, so memory is a staircase rather
//! than a polynomial, and a law of it is [`Bounded`](Shape::Bounded): flat
//! is degree 0, and memory that grows with the size is degree 1.
//!
//! # How wide a band is
//!
//! A band is there to fail when the component gets slower, and it should
//! fail before the cost has grown by half: its top is below one and a half
//! times the coefficient it was measured at. It runs from about three
//! quarters to about five quarters of that coefficient, as `12..=20`
//! around the 16 of `binary_add`. Patterns whose coefficients differ get a
//! law each, so that no band has to cover two of them. A law holds on
//! every machine the tests check it on, the one that shares no closed
//! subterm included, so where that machine takes more the band covers both
//! and says so beside it. A law of memory keeps its own collection policy
//! there: what it counts is what that policy sees. A [`Bounded`](Shape::Bounded) law has to cover
//! the cost per `k^d` at every size, which lower terms make wider at small
//! sizes; such a law starts at a size where its band can still meet the
//! rule, and says beside it what the cost spans.
//!
//! A group states its laws in its own table, with a function of its
//! handles, and so the laws of every group are found without a list of
//! them anywhere ([`Components::laws`](crate::Components::laws), which
//! lists each as a [`ListedLaw`] with its group and a key):
//!
//! ```text
//! component_group! {
//!     pub struct BinaryNumerals {
//!         family: "natural",
//!         group: "binary",
//!         names: Naming::Prefixed(&["binary"]),
//!         definitions: include_str!("definitions.lam"),
//!         laws: laws::laws,      // fn laws(binary: &BinaryNumerals) -> Vec<Law>
//!     }
//!     …
//! }
//! ```
//!
//! A test checks every law of the standard library, and another the table
//! of closed forms below.
//!
//! # The closed forms of the standard library
//!
#![doc = include_str!("closed_forms.md")]
//!
//! This is [`ClosedForms::standard`]. After a change that moves the
//! numbers, regenerate the table and say in the commit why they moved:
//!
//! ```sh
//! cargo run -p lambda-library --example cost_table closed-forms \
//!     > crates/library/src/cost/law/closed_forms.md
//! ```

mod closed;
mod failure;
mod growth;
mod kind;
mod listed;
mod pattern;
mod polynomial;
mod sharing;
#[cfg(test)]
mod tests;
mod unit;
mod workload;

pub use self::closed::{ClosedForm, ClosedForms};
pub use self::failure::{LawFailure, LawFailureKind};
pub use self::growth::{Growth, Series, Shape};
pub use self::kind::{Law, LawKind};
pub use self::listed::ListedLaw;
pub use self::pattern::{Input, Pattern, Seed};
pub(crate) use self::pattern::{SplitMix, Xorshift};
pub use self::polynomial::{MAXIMUM_DEGREE, Polynomial};
pub use self::sharing::{Gap, SharingPair};
pub use self::unit::Unit;
pub use self::workload::Workload;
