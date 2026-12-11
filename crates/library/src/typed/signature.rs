//! Types as run-time values.

use std::fmt;

/// The type of a component, as a value that can be printed and compared.
///
/// A signature mirrors the marker types of this module one to one;
/// [`TermType::signature`](super::TermType::signature) turns a marker into
/// its signature. It prints in the notation of typed functional languages:
/// `Binary → Binary → Binary`, `(A → B) → List A → List B`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Signature {
    /// [`Boolean`](super::Boolean).
    Boolean,
    /// [`Comparison`](super::Comparison).
    Comparison,
    /// [`Church`](super::Church).
    Church,
    /// [`Binary`](super::Binary).
    Binary,
    /// [`Pair`](super::Pair) of the two given types.
    Pair(Box<Signature>, Box<Signature>),
    /// [`List`](super::List) of the given type.
    List(Box<Signature>),
    /// [`Optional`](super::Optional) value of the given type.
    Optional(Box<Signature>),
    /// [`Function`](super::Function) from the first type to the second.
    Function(Box<Signature>, Box<Signature>),
    /// A type variable ([`Parameter`](super::Parameter)) with its name.
    Parameter(char),
}

impl Signature {
    /// The signature of a pair.
    #[must_use]
    pub fn pair(first: Self, second: Self) -> Self {
        Self::Pair(Box::new(first), Box::new(second))
    }

    /// The signature of a list.
    #[must_use]
    pub fn list(element: Self) -> Self {
        Self::List(Box::new(element))
    }

    /// The signature of an optional value.
    #[must_use]
    pub fn optional(content: Self) -> Self {
        Self::Optional(Box::new(content))
    }

    /// The signature of a function.
    #[must_use]
    pub fn function(argument: Self, result: Self) -> Self {
        Self::Function(Box::new(argument), Box::new(result))
    }

    /// The number of arguments a term of this type takes before it yields
    /// something that is not a function: two for `Church → Church → Church`.
    #[must_use]
    pub fn arity(&self) -> usize {
        let mut arity = 0;
        let mut signature = self;
        while let Self::Function(_, result) = signature {
            arity += 1;
            signature = result;
        }
        arity
    }

    /// Writes the signature. `position` says where it stands, which decides
    /// whether it needs parentheses. The recursion follows the nesting of the
    /// type, which is written by hand and therefore shallow.
    fn write(&self, formatter: &mut fmt::Formatter<'_>, position: Position) -> fmt::Result {
        let parenthesised = match self {
            Self::Boolean | Self::Comparison | Self::Church | Self::Binary | Self::Parameter(_) => {
                false
            }
            Self::Pair(..) | Self::List(_) | Self::Optional(_) => position == Position::Operand,
            Self::Function(..) => position != Position::Result,
        };
        if parenthesised {
            formatter.write_str("(")?;
        }
        match self {
            Self::Boolean => formatter.write_str("Boolean")?,
            Self::Comparison => formatter.write_str("Comparison")?,
            Self::Church => formatter.write_str("Church")?,
            Self::Binary => formatter.write_str("Binary")?,
            Self::Parameter(name) => write!(formatter, "{name}")?,
            Self::Pair(first, second) => {
                formatter.write_str("Pair ")?;
                first.write(formatter, Position::Operand)?;
                formatter.write_str(" ")?;
                second.write(formatter, Position::Operand)?;
            }
            Self::List(element) => {
                formatter.write_str("List ")?;
                element.write(formatter, Position::Operand)?;
            }
            Self::Optional(content) => {
                formatter.write_str("Optional ")?;
                content.write(formatter, Position::Operand)?;
            }
            Self::Function(argument, result) => {
                argument.write(formatter, Position::Argument)?;
                formatter.write_str(" → ")?;
                result.write(formatter, Position::Result)?;
            }
        }
        if parenthesised {
            formatter.write_str(")")?;
        }
        Ok(())
    }
}

/// Where a signature stands inside a larger one.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Position {
    /// At the top, or to the right of an arrow: never parenthesised.
    Result,
    /// To the left of an arrow: a function needs parentheses.
    Argument,
    /// After `Pair`, `List` or `Optional`: anything but a name needs them.
    Operand,
}

impl fmt::Display for Signature {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write(formatter, Position::Result)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        Binary, Boolean, Church, Comparison, Function, List, Optional, Pair, Parameter, TermType,
    };
    use super::Signature;

    fn printed<T: TermType>() -> String {
        T::signature().to_string()
    }

    #[test]
    fn data_types_print_as_their_names() {
        assert_eq!(printed::<Boolean>(), "Boolean");
        assert_eq!(printed::<Comparison>(), "Comparison");
        assert_eq!(printed::<Church>(), "Church");
        assert_eq!(printed::<Binary>(), "Binary");
        assert_eq!(printed::<Parameter<'A'>>(), "A");
    }

    #[test]
    fn arrows_associate_to_the_right() {
        assert_eq!(
            printed::<Function<Binary, Function<Binary, Binary>>>(),
            "Binary → Binary → Binary"
        );
        assert_eq!(
            printed::<Function<Function<Church, Boolean>, Church>>(),
            "(Church → Boolean) → Church"
        );
    }

    #[test]
    fn type_constructors_bind_tighter_than_arrows() {
        assert_eq!(printed::<List<Binary>>(), "List Binary");
        assert_eq!(printed::<Pair<Boolean, Church>>(), "Pair Boolean Church");
        assert_eq!(printed::<Optional<List<Binary>>>(), "Optional (List Binary)");
        assert_eq!(
            printed::<Pair<List<Church>, Function<Church, Church>>>(),
            "Pair (List Church) (Church → Church)"
        );
        assert_eq!(
            printed::<Function<List<Binary>, Function<List<Binary>, Binary>>>(),
            "List Binary → List Binary → Binary"
        );
    }

    #[test]
    fn a_polymorphic_signature_uses_its_parameters_names() {
        type A = Parameter<'A'>;
        type B = Parameter<'B'>;
        assert_eq!(
            printed::<Function<Function<A, B>, Function<List<A>, List<B>>>>(),
            "(A → B) → List A → List B"
        );
    }

    #[test]
    fn arity_counts_the_arguments_of_a_curried_function() {
        assert_eq!(Signature::Church.arity(), 0);
        assert_eq!(<Function<Binary, Function<Binary, Binary>>>::signature().arity(), 2);
        assert_eq!(<Function<Function<Church, Church>, List<Church>>>::signature().arity(), 1);
    }
}
