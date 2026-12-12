//! Comparing terms with their references.

use std::fmt;

use lambda_reduce::Fuel;
use lambda_syntax::{TextLimit, named};
use lambda_term::option::named_option;
use lambda_term::{Depth, TermId};

use super::overflow::ReferenceOverflow;
use super::sampled::Sampled;
use super::specified::Specified;
use crate::encoding::Encoding;
use crate::library::{EvaluateError, Library, LoadError};
use crate::typed::{Function, TermType};

/// The form in which a term is evaluated when it is checked.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum TermForm {
    /// As it was assembled, with every definition spliced in where it is
    /// mentioned.
    #[default]
    Spliced,
    /// [Linked](Library::link), with every definition bound once. The two
    /// forms have the same normal form, and checking both shows it.
    Linked,
}

named_option! {
    TermForm: "form of term" {
        Spliced => "spliced",
        Linked => "linked",
    }
}

/// How a term is compared with its reference.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CheckOptions {
    /// The form in which the term is evaluated.
    pub form: TermForm,
}

/// A term that does not compute what its reference says.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Disagreement {
    /// The name of the component that was being checked, if the check was
    /// of a named component.
    pub component: Option<String>,
    /// The term that was evaluated: the component applied to the arguments
    /// that expose the problem.
    pub term: TermId,
    /// How the term and its reference differ.
    pub kind: DisagreementKind,
}

/// The ways a term can fail to agree with its reference.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum DisagreementKind {
    /// The term did not evaluate to a value of its type at all. (Boxed,
    /// because it is by far the largest of these and a disagreement is
    /// handed back through every check.)
    NoValue(Box<EvaluateError>),
    /// The term evaluated to a different value.
    Different {
        /// The value the term reduced to, formatted for reading.
        computed: String,
        /// The value the reference gives, formatted for reading.
        reference: String,
    },
    /// The reference has nothing to compare with: its native type could not
    /// hold the result. This says nothing against the term; the check was
    /// asked for more than the reference can answer.
    ReferenceOverflow(ReferenceOverflow),
    /// The term was to be checked in its linked form and cannot be linked,
    /// because it is not closed.
    NotClosed {
        /// How many enclosing binders the term would need to be closed.
        free_depth: Depth,
    },
    /// The arguments the term was to be [supplied](super::check_supplied)
    /// with could not be taken from the library: it lacks a component they
    /// are made of. (Boxed, as [`NoValue`](Self::NoValue) is.)
    Unsupplied(Box<LoadError>),
}

impl Disagreement {
    /// The same disagreement, attributed to a named component.
    #[must_use]
    pub fn in_component(mut self, name: &str) -> Self {
        self.component = Some(name.to_owned());
        self
    }

    /// Formats the disagreement together with the term that was evaluated,
    /// or with its size if it is too large to be worth reading.
    #[must_use]
    pub fn render(&self, library: &Library) -> String {
        const LONGEST_PRINTED_TERM: TextLimit = TextLimit::bytes(4_000);
        let term = named::bounded(library.store(), self.term, LONGEST_PRINTED_TERM);
        let detail = match &self.kind {
            DisagreementKind::NoValue(error) => error.render(library),
            DisagreementKind::Different { .. }
            | DisagreementKind::ReferenceOverflow(_)
            | DisagreementKind::NotClosed { .. }
            | DisagreementKind::Unsupplied(_) => self.kind.to_string(),
        };
        let component =
            self.component.as_ref().map_or_else(String::new, |name| format!("`{name}`: "));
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
            Self::ReferenceOverflow(overflow) => write!(formatter, "{overflow}"),
            Self::NotClosed { free_depth } => write!(
                formatter,
                "the term is not closed (it needs {free_depth} more binder(s)), so it cannot be \
                 linked"
            ),
            Self::Unsupplied(error) => {
                write!(
                    formatter,
                    "the arguments it is checked with are not in the library: {error}"
                )
            }
        }
    }
}

impl fmt::Display for Disagreement {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(name) = &self.component {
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
///
/// Every [`Encoding`] is checkable, and so is every function from a
/// sampled type to a checkable one. A type whose terms have no canonical
/// form (a stream, a Church-encoded structure) is neither; it implements
/// this trait itself, by observing the term through components that do
/// return canonical values and checking those:
///
/// ```
/// use std::rc::Rc;
///
/// use lambda_library::reference::native::binary;
/// use lambda_library::{
///     CheckOptions, Checkable, Church, Disagreement, Function, Function2, Library, Signature,
///     Specified, StandardLibrary, TermType, Typed,
/// };
/// use lambda_reduce::Fuel;
///
/// /// A list of Church numerals without end. It has no normal form, so
/// /// there is nothing to decode: it has no `Encoding`.
/// struct Stream;
///
/// impl TermType for Stream {
///     /// The element at each position.
///     type Value = Rc<dyn Fn(u64) -> u64>;
///
///     fn signature() -> Signature {
///         Signature::named("Stream")
///     }
/// }
///
/// impl Checkable for Stream {
///     /// Looks at the first four elements, each of which is a numeral.
///     fn check_with(
///         specified: &Specified<Self>,
///         library: &mut Library,
///         fuel: Fuel,
///         options: CheckOptions,
///     ) -> Result<usize, Disagreement> {
///         let element: Typed<Function2<Church, Stream, Church>> =
///             library.typed("stream_element").expect("defined before a stream is checked");
///         let element = Specified::new(
///             element,
///             binary(|position: u64, stream: Rc<dyn Fn(u64) -> u64>| stream(position)),
///         );
///         let mut evaluations = 0;
///         for position in 0..4 {
///             let store = library.store_mut();
///             let observed = element.apply_to(position, store).apply(specified, store);
///             evaluations += Church::check_with(&observed, library, fuel, options)?;
///         }
///         Ok(evaluations)
///     }
/// }
///
/// let StandardLibrary { mut library, .. } = StandardLibrary::new();
/// // The head of what is left after taking the tail `n` times.
/// library.define("stream_element", "λn s. n (λr. r r (λh t. t)) s s (λh t. h)")?;
/// let from = library.define("stream_from", "fix (λself n. cons n (self (church_successor n)))")?;
/// let from: Specified<Function<Church, Stream>> = Specified::new(
///     Typed::assume(from),
///     Rc::new(|start: u64| -> Result<Rc<dyn Fn(u64) -> u64>, _> {
///         Ok(Rc::new(move |position| start + position))
///     }),
/// );
/// // A function into streams is checked like any other function: on the
/// // samples of its argument, four observations each.
/// let evaluations = <Function<Church, Stream>>::check(&from, &mut library, Fuel::steps(10_000))?;
/// assert_eq!(evaluations % 4, 0);
/// # Ok::<(), lambda_library::Error>(())
/// ```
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
    ) -> Result<usize, Disagreement> {
        Self::check_with(specified, library, fuel, CheckOptions::default())
    }

    /// [`check`](Self::check) with a choice of how the terms are evaluated.
    ///
    /// # Errors
    ///
    /// Fails with the first evaluation that does not agree. Each evaluation
    /// may take up to `fuel` beta-steps.
    fn check_with(
        specified: &Specified<Self>,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<usize, Disagreement>;
}

impl<T: Encoding> Checkable for T {
    fn check_with(
        specified: &Specified<Self>,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<usize, Disagreement> {
        specified.check_with(library, fuel, options).map(|()| 1)
    }
}

impl<A: Sampled, B: Checkable> Checkable for Function<A, B> {
    fn check_with(
        specified: &Specified<Self>,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<usize, Disagreement> {
        let mut evaluations = 0;
        for argument in A::samples(library.store_mut()) {
            let applied = specified.apply(&argument, library.store_mut());
            evaluations += B::check_with(&applied, library, fuel, options)?;
        }
        Ok(evaluations)
    }
}
