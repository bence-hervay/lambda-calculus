//! A component: a definition of the library with one native definition,
//! written against an evaluator of its children.

use std::fmt;

use super::argument::Arguments;
use super::digest::{TermDigest, term_digest};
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
