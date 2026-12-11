//! Comparing terms with their references.

use std::fmt;

use lambda_reduce::Fuel;
use lambda_syntax::named;
use lambda_term::TermId;
use lambda_term::analysis::measure;

use super::sampled::Sampled;
use super::specified::Specified;
use crate::encoding::Encoding;
use crate::library::{EvaluateError, Library};
use crate::typed::{Function, TermType};

/// A term that does not compute what its reference says.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Disagreement {
    /// The name of the component that was being checked, if the check was
    /// of a named component.
    pub component: Option<&'static str>,
    /// The term that was evaluated: the component applied to the arguments
    /// that expose the problem.
    pub term: TermId,
    /// How the term and its reference differ.
    pub kind: DisagreementKind,
}

/// The ways a term can fail to agree with its reference.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum DisagreementKind {
    /// The term did not evaluate to a value of its type at all.
    NoValue(EvaluateError),
    /// The term evaluated to a different value.
    Different {
        /// The value the term reduced to, formatted for reading.
        computed: String,
        /// The value the reference gives, formatted for reading.
        reference: String,
    },
}

impl Disagreement {
    /// The same disagreement, attributed to a named component.
    #[must_use]
    pub fn in_component(mut self, name: &'static str) -> Self {
        self.component = Some(name);
        self
    }

    /// Formats the disagreement together with the term that was evaluated,
    /// or with its size if it is too large to be worth reading.
    #[must_use]
    pub fn render(&self, library: &Library) -> String {
        const LARGEST_PRINTED_TERM: u64 = 2_000;
        let size = measure(library.store(), self.term).tree_nodes;
        let term = if size <= LARGEST_PRINTED_TERM {
            named::print(library.store(), self.term)
        } else {
            format!("a term of {size} nodes")
        };
        let detail = match &self.kind {
            DisagreementKind::NoValue(error) => error.render(library),
            DisagreementKind::Different { .. } => self.kind.to_string(),
        };
        let component = self.component.map_or_else(String::new, |name| format!("`{name}`: "));
        format!("{component}{detail}\n  evaluating {term}")
    }
}

impl fmt::Display for DisagreementKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoValue(error) => write!(formatter, "{error}"),
            Self::Different { computed, reference } => {
                write!(formatter, "the term reduces to {computed}, the reference says {reference}")
            }
        }
    }
}

impl fmt::Display for Disagreement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(name) = self.component {
            write!(formatter, "`{name}`: ")?;
        }
        write!(formatter, "{}", self.kind)
    }
}

impl std::error::Error for Disagreement {}

/// A type whose specified terms can be checked without further input.
///
/// Data is checked by evaluating it. A function is checked by applying it
/// to each of its argument type's [samples](Sampled) and checking every
/// result, which for a curried function of several arguments tries every
/// combination.
pub trait Checkable: TermType {
    /// Compares `specified` with its reference and returns the number of
    /// evaluations that were compared.
    ///
    /// # Errors
    ///
    /// Fails with the first evaluation that does not agree. Each evaluation
    /// may take up to `fuel` beta-steps.
    fn check(
        specified: &Specified<Self>,
        library: &mut Library,
        fuel: Fuel,
    ) -> Result<usize, Disagreement>;
}

impl<T: Encoding> Checkable for T {
    fn check(
        specified: &Specified<Self>,
        library: &mut Library,
        fuel: Fuel,
    ) -> Result<usize, Disagreement> {
        specified.check(library, fuel).map(|()| 1)
    }
}

impl<A: Sampled, B: Checkable> Checkable for Function<A, B> {
    fn check(
        specified: &Specified<Self>,
        library: &mut Library,
        fuel: Fuel,
    ) -> Result<usize, Disagreement> {
        let mut evaluations = 0;
        for argument in A::samples(library.store_mut()) {
            let applied = specified.apply(&argument, library.store_mut());
            evaluations += B::check(&applied, library, fuel)?;
        }
        Ok(evaluations)
    }
}
