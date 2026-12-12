//! Cases: a term and what reducing it is expected to lead to.
//!
//! A case keeps its terms the way its source wrote them and reads them into a
//! store only on request, so a large collection can be walked one case at a
//! time, each in a fresh store, without ever holding all of it decoded.

mod decode;
mod mark;
mod written;

use std::sync::Arc;

use lambda_syntax::LineNumber;

pub use self::decode::{CaseError, CasePart, DecodeCause, Decoded};
pub use self::mark::Mark;
pub(crate) use self::written::{BlcCase, Definition, NamedCase, Written};

/// What reducing a term is expected to lead to.
///
/// The parameter is how terms are represented: a case as it is written holds
/// text or bits, a [`Decoded`] case holds [`TermId`](lambda_term::TermId)s.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Expectation<Term> {
    /// The term has this beta-normal form.
    NormalForm(Term),
    /// The term has no normal form: every way of reducing it goes on forever.
    Diverges,
}

impl<Term> Expectation<Term> {
    /// The expected normal form, or `None` if the term is expected to diverge.
    #[must_use]
    pub fn normal_form(&self) -> Option<&Term> {
        match self {
            Self::NormalForm(term) => Some(term),
            Self::Diverges => None,
        }
    }

    /// Whether the term is expected to have no normal form.
    #[must_use]
    pub fn is_divergence(&self) -> bool {
        match self {
            Self::NormalForm(_) => false,
            Self::Diverges => true,
        }
    }
}

/// A named term and what reducing it is expected to lead to, not yet read
/// into a store.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Case {
    suite: Arc<str>,
    name: String,
    line: LineNumber,
    written: Written,
}

impl Case {
    /// A case of `suite` written in the named notation, starting on `line`
    /// of its file.
    pub(crate) fn named(suite: Arc<str>, name: String, line: LineNumber, case: NamedCase) -> Self {
        Self { suite, name, line, written: Written::Named(case) }
    }

    /// A case of `suite` written in binary lambda calculus on `line` of its
    /// file.
    pub(crate) fn blc(suite: Arc<str>, name: String, line: LineNumber, case: BlcCase) -> Self {
        Self { suite, name, line, written: Written::Blc(case) }
    }

    /// The name of the suite the case belongs to: that of a
    /// [`Suite`](crate::Suite) for the cases of the embedded suites, and
    /// otherwise the one given to [`text::read`](crate::text::read) or to
    /// [`BlcPairs`](crate::external::pairs::BlcPairs).
    #[must_use]
    pub fn suite(&self) -> &str {
        &self.suite
    }

    /// The name of the case, unique within its suite.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The line of its source on which the case starts.
    #[must_use]
    pub fn line(&self) -> LineNumber {
        self.line
    }

    /// The names of the free variables the term and its normal form may use,
    /// outermost first: the order
    /// [`ParseOptions::free_variables`](lambda_syntax::named::ParseOptions::free_variables)
    /// and
    /// [`PrintOptions::free_variables`](lambda_syntax::named::PrintOptions::free_variables)
    /// expect. Empty for a case that is closed.
    #[must_use]
    pub fn free_variables(&self) -> &[String] {
        match &self.written {
            Written::Named(case) => &case.free_variables,
            Written::Blc(_) => &[],
        }
    }

    /// What the file says about the case besides its expectation, in the
    /// order it says it. Empty for most cases, and for every case in binary
    /// lambda calculus.
    #[must_use]
    pub fn marks(&self) -> &[Mark] {
        match &self.written {
            Written::Named(case) => &case.marks,
            Written::Blc(_) => &[],
        }
    }

    /// Whether the case expects its term to have no normal form. Answered
    /// without decoding anything.
    #[must_use]
    pub fn expects_divergence(&self) -> bool {
        match &self.written {
            Written::Named(case) => case.expectation.is_divergence(),
            Written::Blc(case) => case.expectation.is_divergence(),
        }
    }
}
