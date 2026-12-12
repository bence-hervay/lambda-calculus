//! Running terms on the machine and reading the results.

use std::fmt;

use lambda_reduce::{
    Fuel, Machine, MachineError, MachineMetrics, MachineOptions, Outcome, ReadBackLimit,
};
use lambda_term::{TermId, TermStore};

use super::Library;
use crate::encoding::{DecodeError, Encoding};
use crate::typed::Typed;

/// A normal form and what it cost to reach it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Normalized {
    /// The normal form, in the library's store.
    pub term: TermId,
    /// What the machine did to get there.
    pub metrics: MachineMetrics,
}

/// A reduction was stopped because it used up its fuel. The term may have no
/// normal form at all, or merely need more steps than it was allowed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OutOfFuel {
    /// The fuel the reduction was given.
    pub fuel: Fuel,
}

/// Why a term could not be normalised.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NormalizeError {
    /// The reduction did not finish within its fuel.
    OutOfFuel(OutOfFuel),
    /// The term, or its normal form, does not fit the machine.
    Machine(MachineError),
}

/// Why a term could not be evaluated to a value.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum EvaluateError {
    /// The reduction did not finish.
    Normalize(NormalizeError),
    /// The reduction finished, but its result is not an encoded value of the
    /// expected type: the term was not what its type claimed.
    WrongShape {
        /// The normal form that was reached.
        normal_form: TermId,
        /// Why it does not decode.
        error: DecodeError,
    },
}

impl Library {
    /// Reduces `term` to its normal form on the reduction machine.
    ///
    /// The normal form is added to the library's store. `term` should be
    /// closed, as everything built from definitions and encoded values is.
    ///
    /// # Errors
    ///
    /// Fails if the machine needs more than `fuel` beta-steps, or if the
    /// term or its normal form does not fit the machine.
    pub fn normalize(&mut self, term: TermId, fuel: Fuel) -> Result<Normalized, NormalizeError> {
        self.normalize_with(term, fuel, MachineOptions::default())
    }

    /// [`normalize`](Self::normalize) on a machine with the given options:
    /// whether it shares closed subterms, and when it collects garbage.
    /// The normal form is the same whatever they are; what the reduction
    /// costs is not.
    ///
    /// # Errors
    ///
    /// Fails where [`normalize`](Self::normalize) does.
    pub fn normalize_with(
        &mut self,
        term: TermId,
        fuel: Fuel,
        options: MachineOptions,
    ) -> Result<Normalized, NormalizeError> {
        run_machine(&mut self.store, term, fuel, options)
    }

    /// Reduces `term` to its normal form and decodes it as a value of the
    /// term's type.
    ///
    /// # Errors
    ///
    /// Fails if the machine needs more than `fuel` beta-steps, and if the
    /// normal form is not the canonical encoding of a value.
    pub fn evaluate<T: Encoding>(
        &mut self,
        term: Typed<T>,
        fuel: Fuel,
    ) -> Result<T::Value, EvaluateError> {
        let normalized = self.normalize(term.term(), fuel).map_err(EvaluateError::Normalize)?;
        T::decode(&self.store, normalized.term)
            .map_err(|error| EvaluateError::WrongShape { normal_form: normalized.term, error })
    }
}

/// Reduces `term` to its normal form in `store`, on a machine with the
/// given options. Every run of the machine in this crate goes through here.
pub(crate) fn run_machine(
    store: &mut TermStore,
    term: TermId,
    fuel: Fuel,
    options: MachineOptions,
) -> Result<Normalized, NormalizeError> {
    let mut machine = Machine::new(store, term, options).map_err(NormalizeError::Machine)?;
    let read_back = ReadBackLimit::UNLIMITED;
    match machine.run(store, fuel, read_back).map_err(NormalizeError::Machine)? {
        Outcome::Finished(term) => Ok(Normalized { term, metrics: *machine.metrics() }),
        Outcome::OutOfFuel(()) => Err(NormalizeError::OutOfFuel(OutOfFuel { fuel })),
        Outcome::OutOfReadBack(()) => unreachable!("reading back is not limited"),
    }
}

impl EvaluateError {
    /// Formats the error together with the offending part of the normal
    /// form, which lives in `library`.
    #[must_use]
    pub fn render(&self, library: &Library) -> String {
        match self {
            Self::Normalize(_) => self.to_string(),
            Self::WrongShape { error, .. } => {
                format!("the normal form has the wrong shape: {}", error.render(library.store()))
            }
        }
    }
}

impl fmt::Display for OutOfFuel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "no normal form within {} beta-steps", self.fuel.get())
    }
}

impl fmt::Display for EvaluateError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Normalize(error) => write!(formatter, "{error}"),
            Self::WrongShape { error, .. } => {
                write!(formatter, "the normal form has the wrong shape: {error}")
            }
        }
    }
}

impl fmt::Display for NormalizeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfFuel(out_of_fuel) => write!(formatter, "{out_of_fuel}"),
            Self::Machine(error) => write!(formatter, "{error}"),
        }
    }
}

impl std::error::Error for OutOfFuel {}

impl std::error::Error for NormalizeError {}

impl std::error::Error for EvaluateError {}

#[cfg(test)]
mod tests {
    use lambda_term::Depth;

    use super::*;
    use lambda_reduce::CollectionPolicy;

    use crate::encoding::Found;
    use crate::typed::{Boolean, Church, List, Signature, TermType};

    const OMEGA: &str = "(λx. x x) (λx. x x)";

    fn library() -> Library {
        let mut library = Library::new();
        library.define("add", "λm n f x. m f (n f x)").unwrap();
        library.define("two", "λf x. f (f x)").unwrap();
        library
    }

    #[test]
    fn normalising_reduces_on_the_machine_and_reports_what_it_cost() {
        let mut library = library();
        let term = library.parse("add two two").unwrap();
        let normalized = library.normalize(term, Fuel::steps(100)).unwrap();
        let four = library.encode::<Church>(&4);
        assert_eq!(normalized.term, four.term());
        assert!(normalized.metrics.beta_steps > 0);
        assert!(normalized.metrics.instructions >= normalized.metrics.beta_steps);
        // A normal form costs nothing.
        let again = library.normalize(normalized.term, Fuel::steps(0)).unwrap();
        assert_eq!((again.term, again.metrics.beta_steps), (normalized.term, 0));
    }

    #[test]
    fn the_options_of_the_machine_change_the_cost_and_not_the_normal_form() {
        let mut library = library();
        // (add two two) is closed and used four times.
        let term = library.parse("(λn. add (add n n) (add n n)) (add two two)").unwrap();
        let fuel = Fuel::steps(1_000);
        let shared = library.normalize(term, fuel).unwrap();
        assert_eq!(
            library.normalize_with(term, fuel, MachineOptions::DEFAULT),
            Ok(shared),
            "the default options are those of `normalize`"
        );
        let stressed =
            MachineOptions { collection: CollectionPolicy::STRESS, ..MachineOptions::DEFAULT };
        let collected = library.normalize_with(term, fuel, stressed).unwrap();
        assert_eq!(collected.term, shared.term);
        assert_eq!(collected.metrics.beta_steps, shared.metrics.beta_steps);
        let unshared = MachineOptions { share_closed_subterms: false, ..MachineOptions::DEFAULT };
        let copied = library.normalize_with(term, fuel, unshared).unwrap();
        assert_eq!(copied.term, shared.term);
        // Fuel is counted the same way under every option.
        let short = Fuel::steps(copied.metrics.beta_steps - 1);
        assert_eq!(
            library.normalize_with(term, short, unshared),
            Err(NormalizeError::OutOfFuel(OutOfFuel { fuel: short }))
        );
    }

    #[test]
    fn evaluating_decodes_the_normal_form() {
        let mut library = library();
        let term = Typed::<Church>::assume(library.parse("add two (add two two)").unwrap());
        assert_eq!(library.evaluate(term, Fuel::steps(100)), Ok(6));
        let list = Typed::<List<Church>>::assume(
            library.parse("λn c. c (add two two) (λn c. c two (λn c. n))").unwrap(),
        );
        assert_eq!(library.evaluate(list, Fuel::steps(100)), Ok(vec![4, 2]));
    }

    #[test]
    fn a_term_without_a_normal_form_runs_out_of_fuel() {
        let mut library = library();
        let omega = library.parse(OMEGA).unwrap();
        let fuel = Fuel::steps(1_000);
        assert_eq!(
            library.normalize(omega, fuel),
            Err(NormalizeError::OutOfFuel(OutOfFuel { fuel }))
        );
        let error = library.evaluate(Typed::<Boolean>::assume(omega), fuel).unwrap_err();
        assert_eq!(error, EvaluateError::Normalize(NormalizeError::OutOfFuel(OutOfFuel { fuel })));
        assert_eq!(error.to_string(), "no normal form within 1000 beta-steps");
        assert_eq!(error.render(&library), "no normal form within 1000 beta-steps");
    }

    #[test]
    fn the_fuel_limit_is_exact() {
        let mut library = library();
        let term = library.parse("add two two").unwrap();
        let needed = library.normalize(term, Fuel::UNLIMITED).unwrap().metrics.beta_steps;
        assert!(library.normalize(term, Fuel::steps(needed)).is_ok());
        let short = Fuel::steps(needed - 1);
        assert_eq!(
            library.normalize(term, short),
            Err(NormalizeError::OutOfFuel(OutOfFuel { fuel: short }))
        );
    }

    #[test]
    fn a_normal_form_of_the_wrong_shape_is_told_apart_from_running_out_of_fuel() {
        let mut library = library();
        // The handle claims a boolean, but the term reduces to a numeral.
        let term = Typed::<Boolean>::assume(library.parse("add two two").unwrap());
        let error = library.evaluate(term, Fuel::steps(100)).unwrap_err();
        let four = library.encode::<Church>(&4).term();
        let EvaluateError::WrongShape { normal_form, error: decoding } = &error else {
            panic!("expected a wrong shape, got {error}");
        };
        assert_eq!(*normal_form, four);
        assert_eq!(decoding.expected, Boolean::signature());
        assert_eq!(decoding.expected, Signature::named("Boolean"));
        assert_eq!(decoding.found, Found::Fields { alternative: 0, expected: 0, found: 1 });
        assert_eq!(decoding.term, four);
        assert_eq!(
            error.to_string(),
            "the normal form has the wrong shape: expected a value of type `Boolean`, found \
             constructor 0 with 1 field(s) where it takes 0"
        );
        assert_eq!(error.render(&library), format!("{error}\n  decoding λa b. a (a (a (a b)))"));
    }

    #[test]
    fn the_eta_short_one_of_the_textbook_power_is_a_wrong_shape() {
        // λm n. n m is exponentiation, and m⁰ comes out as λx. x.
        let mut library = library();
        library.define("textbook_power", "λm n. n m").unwrap();
        let cube =
            Typed::<Church>::assume(library.parse("textbook_power two (add two two)").unwrap());
        assert_eq!(library.evaluate(cube, Fuel::steps(1_000)), Ok(16));
        let unit = Typed::<Church>::assume(library.parse("textbook_power two (λf x. x)").unwrap());
        let error = library.evaluate(unit, Fuel::steps(1_000)).unwrap_err();
        let EvaluateError::WrongShape { error: decoding, .. } = error else {
            panic!("expected a wrong shape, got {error}");
        };
        assert_eq!(decoding.found, Found::Binders { expected: 2, found: 1 });
    }

    #[test]
    fn an_open_term_normalises_but_does_not_decode() {
        let mut library = library();
        let free = library.store_mut().var(lambda_term::Index::ZERO);
        let term = Typed::<Church>::assume(free);
        let error = library.evaluate(term, Fuel::steps(10)).unwrap_err();
        let EvaluateError::WrongShape { error: decoding, .. } = error else {
            panic!("expected a wrong shape, got {error}");
        };
        assert_eq!(decoding.found, Found::FreeVariables { free_depth: Depth::new(1) });
    }
}
