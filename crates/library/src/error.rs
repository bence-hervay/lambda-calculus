//! One error type for callers that go through several stages.

use std::fmt;

use crate::cost::{CostError, UnknownName};
use crate::encoding::DecodeError;
use crate::library::{DefineError, EvaluateError, LoadError, OutOfFuel};
use crate::reference::Disagreement;

/// Anything that can go wrong in this crate.
///
/// Every stage has an error type of its own, and its functions return that
/// one. This is their union, for a caller that defines, evaluates and
/// measures in one go and wants to use `?` throughout:
///
/// ```
/// use lambda_library::typed::{Church, Typed};
/// use lambda_library::{Error, Library};
/// use lambda_reduce::Fuel;
///
/// fn four() -> Result<u64, Error> {
///     let mut library = Library::new();
///     let two = library.define("two", "λf x. f (f x)")?;
///     let twice_two = library.define("twice_two", "λf. two (two f)")?;
///     assert_ne!(two, twice_two);
///     Ok(library.evaluate(Typed::<Church>::assume(twice_two), Fuel::steps(100))?)
/// }
/// assert_eq!(four(), Ok(4));
/// ```
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Error {
    /// A single definition was rejected.
    Define(DefineError),
    /// A definition file was rejected.
    Load(LoadError),
    /// A term did not evaluate to a value of its type.
    Evaluate(EvaluateError),
    /// A normal form is not the encoding of a value.
    Decode(DecodeError),
    /// A term could not be measured.
    Cost(CostError),
    /// A term does not compute what its reference says.
    Disagreement(Disagreement),
    /// A name does not name an operation or a kind of numeral.
    UnknownName(UnknownName),
}

impl From<DefineError> for Error {
    fn from(error: DefineError) -> Self {
        Self::Define(error)
    }
}

impl From<LoadError> for Error {
    fn from(error: LoadError) -> Self {
        Self::Load(error)
    }
}

impl From<EvaluateError> for Error {
    fn from(error: EvaluateError) -> Self {
        Self::Evaluate(error)
    }
}

impl From<OutOfFuel> for Error {
    fn from(error: OutOfFuel) -> Self {
        Self::Evaluate(EvaluateError::OutOfFuel(error))
    }
}

impl From<DecodeError> for Error {
    fn from(error: DecodeError) -> Self {
        Self::Decode(error)
    }
}

impl From<CostError> for Error {
    fn from(error: CostError) -> Self {
        Self::Cost(error)
    }
}

impl From<Disagreement> for Error {
    fn from(error: Disagreement) -> Self {
        Self::Disagreement(error)
    }
}

impl From<UnknownName> for Error {
    fn from(error: UnknownName) -> Self {
        Self::UnknownName(error)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Define(error) => error.fmt(formatter),
            Self::Load(error) => error.fmt(formatter),
            Self::Evaluate(error) => error.fmt(formatter),
            Self::Decode(error) => error.fmt(formatter),
            Self::Cost(error) => error.fmt(formatter),
            Self::Disagreement(error) => error.fmt(formatter),
            Self::UnknownName(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(match self {
            Self::Define(error) => error,
            Self::Load(error) => error,
            Self::Evaluate(error) => error,
            Self::Decode(error) => error,
            Self::Cost(error) => error,
            Self::Disagreement(error) => error,
            Self::UnknownName(error) => error,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use lambda_reduce::Fuel;

    use super::*;
    use crate::cost::{Budget, Numerals, measure};
    use crate::encoding::Encoding;
    use crate::library::{DefinitionFile, Library};
    use crate::reference::Specified;
    use crate::typed::{Boolean, Church, Typed};

    /// Runs one stage after the other until the one that is asked to fail.
    fn stages(failing: usize) -> Result<(), Error> {
        let mut library = Library::new();
        let name = if failing == 0 { "not a name" } else { "identity" };
        let identity = library.define(name, "λx. x")?;
        // λx y. y is the boolean false and the Church numeral zero.
        let text = if failing == 1 { "identity = λx. x" } else { "falsity = λx y. y" };
        library.load(&DefinitionFile { name: "stages.lam", text })?;
        let omega = library.parse("(λx. x x) (λx. x x)").expect("the term is well-formed");
        let fuel = Fuel::steps(50);
        library.normalize(if failing == 2 { omega } else { identity }, fuel)?;
        let falsity = library.lookup("falsity").expect("the file defined it");
        let claimed = if failing == 3 { identity } else { falsity };
        library.evaluate(Typed::<Boolean>::assume(claimed), fuel)?;
        Church::decode(library.store(), if failing == 4 { identity } else { falsity })?;
        let term = if failing == 5 { omega } else { identity };
        measure(library.store(), term, Budget::machine_only(fuel))?;
        Specified::<Boolean>::new(Typed::assume(falsity), failing == 6)
            .check(&mut library, fuel)?;
        (if failing == 7 { "decimal" } else { "binary" }).parse::<Numerals>()?;
        Ok(())
    }

    #[test]
    fn every_stage_converts_into_the_crate_error() {
        let kinds: Vec<&str> = (0..=8)
            .map(|failing| match stages(failing) {
                Err(Error::Define(_)) => "define",
                Err(Error::Load(_)) => "load",
                Err(Error::Evaluate(EvaluateError::OutOfFuel(_))) => "out of fuel",
                Err(Error::Evaluate(EvaluateError::WrongShape { .. })) => "wrong shape",
                Err(Error::Decode(_)) => "decode",
                Err(Error::Cost(_)) => "cost",
                Err(Error::Disagreement(_)) => "disagreement",
                Err(Error::UnknownName(_)) => "unknown name",
                Ok(()) => "fine",
            })
            .collect();
        assert_eq!(
            kinds,
            [
                "define",
                "load",
                "out of fuel",
                "wrong shape",
                "decode",
                "cost",
                "disagreement",
                "unknown name",
                "fine"
            ]
        );
    }

    #[test]
    fn the_crate_error_reads_like_the_error_it_wraps() {
        for failing in 0..8 {
            let error = stages(failing).unwrap_err();
            let source = error.source().expect("every alternative wraps an error");
            assert_eq!(error.to_string(), source.to_string(), "stage {failing}");
            assert!(!error.to_string().is_empty());
        }
    }
}
