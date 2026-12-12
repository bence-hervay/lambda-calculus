//! One error type for callers that go through several stages.

use std::fmt;

use lambda_syntax::SyntaxError;
use lambda_term::option::UnknownName;

use crate::components::NoSuchField;
use crate::cost::CostError;
use crate::encoding::DecodeError;
use crate::library::{DefineError, EvaluateError, LinkError, LoadError, NormalizeError, OutOfFuel};
use crate::reference::{Disagreement, ReferenceOverflow};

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
    /// A text is not a term: it is malformed, or it mentions a name that is
    /// neither bound nor defined.
    Syntax(SyntaxError),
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
    /// A term that is not closed cannot be linked.
    Link(LinkError),
    /// A native reference could not represent its result.
    ReferenceOverflow(ReferenceOverflow),
    /// A tuple was asked for a field it does not have.
    NoSuchField(NoSuchField),
}

impl From<SyntaxError> for Error {
    fn from(error: SyntaxError) -> Self {
        Self::Syntax(error)
    }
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
        Self::Evaluate(EvaluateError::Normalize(NormalizeError::OutOfFuel(error)))
    }
}

impl From<NormalizeError> for Error {
    fn from(error: NormalizeError) -> Self {
        Self::Evaluate(EvaluateError::Normalize(error))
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

impl From<LinkError> for Error {
    fn from(error: LinkError) -> Self {
        Self::Link(error)
    }
}

impl From<ReferenceOverflow> for Error {
    fn from(error: ReferenceOverflow) -> Self {
        Self::ReferenceOverflow(error)
    }
}

impl From<NoSuchField> for Error {
    fn from(error: NoSuchField) -> Self {
        Self::NoSuchField(error)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Syntax(error) => error.fmt(formatter),
            Self::Define(error) => error.fmt(formatter),
            Self::Load(error) => error.fmt(formatter),
            Self::Evaluate(error) => error.fmt(formatter),
            Self::Decode(error) => error.fmt(formatter),
            Self::Cost(error) => error.fmt(formatter),
            Self::Disagreement(error) => error.fmt(formatter),
            Self::UnknownName(error) => error.fmt(formatter),
            Self::Link(error) => error.fmt(formatter),
            Self::ReferenceOverflow(error) => error.fmt(formatter),
            Self::NoSuchField(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(match self {
            Self::Syntax(error) => error,
            Self::Define(error) => error,
            Self::Load(error) => error,
            Self::Evaluate(error) => error,
            Self::Decode(error) => error,
            Self::Cost(error) => error,
            Self::Disagreement(error) => error,
            Self::UnknownName(error) => error,
            Self::Link(error) => error,
            Self::ReferenceOverflow(error) => error,
            Self::NoSuchField(error) => error,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use lambda_reduce::Fuel;

    use super::*;
    use crate::components::{ComponentGroup, Tuples};
    use crate::cost::{MeasureOptions, Numerals, measure_with};
    use crate::encoding::Encoding;
    use crate::library::{DefinitionFile, Library};
    use crate::reference::Specified;
    use crate::reference::native::unary;
    use crate::typed::{Boolean, Church, Function, Typed};

    /// Runs one stage after the other until the one that is asked to fail.
    fn stages(failing: usize) -> Result<(), Error> {
        let mut library = Library::new();
        let name = if failing == 0 { "not a name" } else { "identity" };
        let identity = library.define(name, "λx. x")?;
        // λx y. y is the boolean false and the Church numeral zero.
        let text = if failing == 1 { "identity = λx. x" } else { "falsity = λx y. y" };
        library.load(&DefinitionFile { name: "stages.lam", text, family: None })?;
        let omega =
            library.parse(if failing == 8 { "(λx. x" } else { "(λx. x x) (λx. x x)" })?;
        let fuel = Fuel::steps(50);
        library.normalize(if failing == 2 { omega } else { identity }, fuel)?;
        let falsity = library.lookup("falsity").expect("the file defined it");
        let claimed = if failing == 3 { identity } else { falsity };
        library.evaluate(Typed::<Boolean>::assume(claimed), fuel)?;
        Church::decode(library.store(), if failing == 4 { identity } else { falsity })?;
        let term = if failing == 5 { omega } else { identity };
        measure_with(library.store(), term, fuel, MeasureOptions::MACHINE_ONLY)?;
        Specified::<Boolean>::new(Typed::assume(falsity), failing == 6)
            .check(&mut library, fuel)?;
        (if failing == 7 { "decimal" } else { "binary" }).parse::<Numerals>()?;
        // λf x. f (x applied to nothing bound outside): an open body.
        let body = library.parse("λx. x")?;
        let open = match library.store().node(body) {
            lambda_term::Node::Abs(inner) if failing == 9 => inner,
            _ => body,
        };
        library.link(open)?;
        // The successor of the largest number a Church reference holds.
        let successor = Specified::<Function<Church, Church>>::new(
            Typed::assume(identity),
            unary(|number: u64| number.checked_add(1)),
        );
        let largest = if failing == 10 { u64::MAX } else { 1 };
        let largest = Specified::<Church>::new(Typed::assume(identity), largest);
        successor.apply(&largest, library.store_mut()).reference().map(drop)?;
        let pairs = Tuples::<2>::load(&mut library)?;
        pairs.get::<Church>(if failing == 11 { 2 } else { 1 })?;
        Ok(())
    }

    #[test]
    fn every_stage_converts_into_the_crate_error() {
        let kinds: Vec<&str> = (0..=12)
            .map(|failing| match stages(failing) {
                Err(Error::Syntax(_)) => "syntax",
                Err(Error::Define(_)) => "define",
                Err(Error::Load(_)) => "load",
                Err(Error::Evaluate(EvaluateError::Normalize(NormalizeError::OutOfFuel(_)))) => {
                    "out of fuel"
                }
                Err(Error::Evaluate(EvaluateError::Normalize(NormalizeError::Machine(_)))) => {
                    "machine"
                }
                Err(Error::Evaluate(EvaluateError::WrongShape { .. })) => "wrong shape",
                Err(Error::Decode(_)) => "decode",
                Err(Error::Cost(_)) => "cost",
                Err(Error::Disagreement(_)) => "disagreement",
                Err(Error::UnknownName(_)) => "unknown name",
                Err(Error::Link(_)) => "link",
                Err(Error::ReferenceOverflow(_)) => "reference overflow",
                Err(Error::NoSuchField(_)) => "no such field",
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
                "syntax",
                "link",
                "reference overflow",
                "no such field",
                "fine"
            ]
        );
    }

    #[test]
    fn the_crate_error_reads_like_the_error_it_wraps() {
        for failing in 0..12 {
            let error = stages(failing).unwrap_err();
            let source = error.source().expect("every alternative wraps an error");
            assert_eq!(error.to_string(), source.to_string(), "stage {failing}");
            assert!(!error.to_string().is_empty());
        }
    }
}
