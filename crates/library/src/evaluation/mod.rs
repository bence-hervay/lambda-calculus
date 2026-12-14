//! Evaluating applications of components, each by a policy of its own.
//!
//! Components form a hierarchy: a scalar operation, a row's dot product,
//! a product of a matrix and a vector, a head's attention, a whole step
//! of a model. Each is a [`Component`]: a closed term of the library,
//! named by its definition, and one native definition that says what the
//! term computes by applying the components below it through an
//! [`Evaluator`]. That decomposition is the reference; there is no second
//! definition to keep in step with it.
//!
//! * [`Native`] computes every application by its native definition,
//!   dispatched statically: the hierarchy runs as fast as the same
//!   arithmetic written out, and [`native`] is the reference of every
//!   component.
//! * [`Staged`] asks a [`Policy`], for every application, whether to
//!   compute it natively, to reduce its term, to do both and compare, or
//!   to descend into its native definition and stage every child the same
//!   way, and tells an [`Observer`] of each application: what a journal
//!   of a run is made from.
//!
//! A component is known by its [`ComponentIdentity`], the name of its
//! definition and the [`TermDigest`](lambda_term::TermDigest) of its term, so that evidence about a
//! component belongs to the term it was gathered on. Its arguments are
//! [`Encoding`](crate::Encoding) values, passed to the native definition by
//! reference, or [`Owned`] where the definition takes them over; a large
//! input is passed by name, a [`Held`] constant ([`Constant`]) or a
//! [`Kept`] list that a run adds to ([`Log`]), so that a journal refers to
//! it without copying it. A constant whose term is not an encoding to read
//! back, such as a table whose trie unfolds as lookups reach it, is built
//! once under the limit its builder enforces and passed as a [`HeldTerm`]
//! ([`Built`]).
//!
//! Nothing is encoded twice in a store that need not be. A held constant
//! builds its term the first time it is passed and finds it after; a
//! [`Shared`] argument is passed with the [`TermCell`] of its term, which
//! a native definition keeps beside a value it passes to many
//! applications, and which every row of a held constant ([`Held::row`])
//! and every entry of a kept list ([`Kept::entry`]) has of its own, so
//! that a row is passed as the subterm of its matrix's term and a journal
//! names it by the matrix and the row ([`Origin`]).
//!
//! A staged evaluator reduces in one [`Session`](lambda_reduce::Session)
//! of the machine, so that its reductions together stand for one chain of
//! bindings rather than for terms reduced apart. A held constant, a row of
//! one and an entry of a kept list are entered once and held as roots for
//! the session's life, with whatever their reductions forced, unless the
//! constant was made with [`Lifetime::Application`], when it and each of
//! its rows are encoded and entered for every application alone; a shared
//! value is entered once and held to the end of the step
//! ([`Evaluator::finish_step`]); any other value is entered for its
//! application alone. What is entered for an application or a step alone
//! is built in a scratch store the evaluator replaces when it has grown,
//! never in the library's. A value many applications read prepared, such as a
//! vector made into what every row of a matrix reads of it, is passed
//! [`PreparedBy`] a [`Preparation`]: the definition applied to the value's
//! root, one root a step, which the first application to need it forces
//! and the rest find forced. [`AppliedBy`] passes a value with a definition
//! named at run time applied to it, held as long as the value is: what the
//! form of a matrix held as data names, its preparation of a vector and
//! its row. A value one application returns and a native definition
//! passes on to the next, such as the page a loop shows its text on, is
//! passed [`Carried`] with the cell
//! [`apply_carried`](Evaluator::apply_carried) gave that application: as
//! its root, held until the cell is dropped, if the application was
//! reduced in the session and the component's results are
//! [carried as roots](Policy::carrying), and entered again otherwise. Each application records which of its
//! arguments were entered and which were roots held from before
//! ([`Passings`]).
//!
//! ```
//! use lambda_library::evaluation::{
//!     Component, ComponentIdentity, Evaluator, Passed, Stage, Staged, native,
//! };
//! use lambda_library::typed::Signed;
//! use lambda_library::{Integer, StandardLibrary};
//! use lambda_reduce::Fuel;
//!
//! /// `integer_add x y`, whose native definition is `x + y`.
//! struct Add;
//!
//! impl Component for Add {
//!     const NAME: &'static str = "integer_add";
//!     type Arguments = (Signed, Signed);
//!     type Result = Signed;
//!
//!     fn native<E: Evaluator>(_: &mut E, (x, y): Passed<'_, Self>) -> Result<Integer, E::Error> {
//!         Ok(x + y)
//!     }
//! }
//!
//! let StandardLibrary { mut library, .. } = StandardLibrary::new();
//! let (x, y) = (Integer::from(-7), Integer::from(30));
//! assert_eq!(native::<Add>((&x, &y)), Integer::from(23));
//! // The term reduced, and compared with the native definition.
//! let compare = |_: &ComponentIdentity| Stage::Compare;
//! let mut comparing = Staged::new(&mut library, compare, Fuel::steps(100_000));
//! assert_eq!(comparing.apply::<Add>((&x, &y)), Ok(Integer::from(23)));
//! ```

mod argument;
mod carried;
mod component;
mod entering;
mod evaluator;
mod held;
mod letters;
mod lifetime;
mod prepared;
mod shared;
mod staged;
mod stepped;
#[cfg(test)]
mod tests;

pub use self::argument::Carried;
pub use self::argument::{
    AppliedBy, Argument, ArgumentVisitor, Arguments, Built, Constant, Log, Owned, PreparedBy,
    Shared,
};
pub use self::carried::{CarriedValue, Carrying};
pub use self::component::Journaling;
pub use self::component::{Component, ComponentIdentity, Output, Passed};
pub(crate) use self::entering::Applying;
pub use self::entering::{Entered, Entering, Passing, Passings};
pub use self::evaluator::{Evaluator, Native, native};
pub use self::held::{Held, HeldName, HeldRow, HeldTerm, Kept, Rows};
pub(crate) use self::letters::Letters;
pub use self::lifetime::Lifetime;
pub use self::prepared::{AppliedValue, Preparation, PreparedValue};
pub use self::shared::{Origin, SharedValue, TermCell};
pub use self::staged::{Application, Descents, Observer, Policy, Stage, Staged, StagedError};
