//! A component: a definition of the library with one native definition,
//! written against an evaluator of its children.

use std::fmt;

use lambda_term::{TermDigest, term_digest};

use super::argument::Arguments;
use super::carried::Carrying;
use super::evaluator::Evaluator;
use crate::encoding::Encoding;
use crate::library::Library;
use crate::typed::TermType;

/// A component of a hierarchy: a closed term of the library, named by
/// its definition, and its native definition, which says what the term
/// computes by applying the components below it through an
/// [`Evaluator`]. There is no other definition: with the plain
/// [`Native`](super::Native) evaluator the native definition is the
/// reference, and with a staged one every child application is reduced,
/// computed natively, compared, or descended into, as a policy says.
pub trait Component: 'static {
    /// The name of the component's definition in the library.
    const NAME: &'static str;

    /// What it is applied to, in order.
    type Arguments: Arguments;

    /// What it gives.
    type Result: Encoding;

    /// How a journal of a run holds what it gives.
    const JOURNALING: Journaling = Journaling::Kept;

    /// How what it gives is passed to the application it is carried to
    /// ([`Carried`](super::Carried)), unless a policy chooses otherwise
    /// ([`Policy::carrying`](super::Policy::carrying)). A root holds what
    /// the machine made of the result, which may reach more than its
    /// normal form; so a component's results are carried as roots only
    /// once that is measured against entering them again, over a long run
    /// with the session collecting: no more work, less time, and what it
    /// holds bounded however long the run.
    const CARRYING: Carrying = Carrying::Entered;

    /// What the component computes, its children applied through
    /// `evaluator`.
    ///
    /// # Errors
    ///
    /// Fails where the evaluator fails on a child.
    fn native<E: Evaluator>(
        evaluator: &mut E,
        arguments: Passed<'_, Self>,
    ) -> Result<Output<Self>, E::Error>;
}

/// How a journal of a run holds the results of a component.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Journaling {
    /// Each result kept as a value, once.
    #[default]
    Kept,
    /// Each result known by its digest and made again, when it is needed,
    /// by reducing the application that gave it: a state that every
    /// application makes from the one before, as a page of text is made
    /// from the page before it and a token's bytes, cheap to make again
    /// and as large as the state, which a journal that kept it would hold
    /// once an application. A journal still keeps one now and then, so
    /// that making one again goes back through a bounded number of
    /// applications.
    Replayed,
    /// Replayed, and what the run shows: a page of the text it writes,
    /// which a journal lists so that the page at any point of the run is
    /// found, the result of the last of them before it.
    Shown,
}

/// What the native definition of `C` receives.
pub type Passed<'a, C> = <<C as Component>::Arguments as Arguments>::Passed<'a>;

/// What `C` gives.
pub type Output<C> = <<C as Component>::Result as TermType>::Value;

/// What tells a component from every other, and from itself after its
/// definition changed: the name of its definition and the digest of its
/// term. Evidence that a component may be computed natively belongs to
/// its identity, so a changed term has to earn it again.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ComponentIdentity {
    /// The name of its definition.
    pub name: &'static str,
    /// The digest of its term, closed, every definition it uses inside it.
    pub digest: TermDigest,
}

impl ComponentIdentity {
    /// The identity of `C` in `library`, if the library defines it.
    #[must_use]
    pub fn of<C: Component>(library: &Library) -> Option<Self> {
        let term = library.lookup(C::NAME)?;
        Some(Self { name: C::NAME, digest: term_digest(library.store(), term) })
    }
}

impl fmt::Display for ComponentIdentity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{} {}", self.name, self.digest)
    }
}
