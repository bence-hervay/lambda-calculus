//! The forms in which the sources of this crate write a case down.

use std::sync::Arc;

use lambda_syntax::blc::Bits;

use super::{Expectation, Mark};

/// A case as its source wrote it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) enum Written {
    /// In the named notation of [`lambda_syntax::named`].
    Named(NamedCase),
    /// In the binary lambda calculus of [`lambda_syntax::blc`].
    Blc(BlcCase),
}

/// A closed term with a name, which the terms of later definitions and cases
/// of the same collection may refer to.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct Definition {
    pub(crate) name: String,
    /// The term in the named notation. It may refer to earlier definitions.
    pub(crate) source: String,
}

/// A case in the named notation, with everything its text refers to.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct NamedCase {
    /// The definitions in scope, in the order they were made. The cases of
    /// one collection share them.
    pub(crate) definitions: Arc<[Definition]>,
    /// The declared free variables, outermost first.
    pub(crate) free_variables: Vec<String>,
    pub(crate) term: String,
    pub(crate) expectation: Expectation<String>,
    /// The marks, in the order of the file.
    pub(crate) marks: Vec<Mark>,
}

/// A case in binary lambda calculus. Its terms are closed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct BlcCase {
    pub(crate) term: Bits,
    pub(crate) expectation: Expectation<Bits>,
}
