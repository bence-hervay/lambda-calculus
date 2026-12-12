//! Types as run-time values.

use std::fmt;

/// The type of a component, as a value that can be printed and compared.
///
/// A signature says at run time what a marker type says at compile time;
/// [`TermType::signature`](super::TermType::signature) turns a marker into
/// its signature. It prints in the notation of typed functional languages:
/// `Binary → Binary → Binary`, `(A → B) → List A → List B`,
/// `Vector Binary 4`.
///
/// The set of types is open: a signature names a data type instead of
/// choosing it from a list, so a marker defined in another crate describes
/// itself exactly as the markers of this one do.
///
/// ```
/// use lambda_library::typed::{Signature, SignatureArgument};
///
/// let rows = Signature::data(
///     "Table",
///     [SignatureArgument::Type(Signature::named("Binary")), SignatureArgument::Size(16)],
/// );
/// let lookup = Signature::function(rows, Signature::named("Binary"));
/// assert_eq!(lookup.to_string(), "Table Binary 16 → Binary");
/// assert_eq!(lookup.arity(), 1);
/// ```
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Signature {
    /// A data type: its name and what it is a type *of*. `Boolean` has no
    /// arguments, `List Binary` has one, `Vector Binary 4` has a type and
    /// a size.
    Data {
        /// The name of the data type, as it is written.
        name: &'static str,
        /// Its arguments, in the order they are written.
        arguments: Vec<SignatureArgument>,
    },
    /// A function ([`Function`](super::Function)).
    Function {
        /// The type of the argument.
        from: Box<Signature>,
        /// The type of the result.
        to: Box<Signature>,
    },
    /// A type variable ([`Parameter`](super::Parameter)).
    Parameter(ParameterName),
}

/// One argument of a data type.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum SignatureArgument {
    /// A type: the `Binary` of `List Binary`.
    Type(Signature),
    /// A size that is part of the type: the `4` of `Vector Binary 4`.
    Size(u64),
    /// A size that the component leaves open, as a type variable leaves a
    /// type open: the `N` of `Vector A N → Optional A`.
    SizeParameter(ParameterName),
}

/// The name of a type variable: one capital letter from `A` to `Z`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ParameterName(char);

impl ParameterName {
    /// The name `letter`, if it is a capital letter from `A` to `Z`.
    #[must_use]
    pub const fn new(letter: char) -> Option<Self> {
        if letter.is_ascii_uppercase() { Some(Self(letter)) } else { None }
    }

    /// The letter.
    #[must_use]
    pub const fn letter(self) -> char {
        self.0
    }

    /// The name that an identifier of Rust spells, if the identifier is a
    /// single capital letter: what a table of components writes for a type
    /// parameter.
    #[must_use]
    pub const fn from_identifier(identifier: &str) -> Option<Self> {
        match identifier.as_bytes() {
            [letter] => Self::new(*letter as char),
            _ => None,
        }
    }
}

impl fmt::Display for ParameterName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

impl fmt::Display for SignatureArgument {
    /// Writes the argument as it stands on its own: a type without
    /// parentheses around it.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Type(signature) => write!(formatter, "{signature}"),
            Self::Size(size) => write!(formatter, "{size}"),
            Self::SizeParameter(name) => write!(formatter, "{name}"),
        }
    }
}

impl From<Signature> for SignatureArgument {
    fn from(signature: Signature) -> Self {
        Self::Type(signature)
    }
}

impl Signature {
    /// The signature of a data type without arguments, such as `Boolean`.
    #[must_use]
    pub const fn named(name: &'static str) -> Self {
        Self::Data { name, arguments: Vec::new() }
    }

    /// The signature of a data type with arguments, such as `List Binary`.
    #[must_use]
    pub fn data(
        name: &'static str,
        arguments: impl IntoIterator<Item = SignatureArgument>,
    ) -> Self {
        Self::Data { name, arguments: arguments.into_iter().collect() }
    }

    /// The signature of a function.
    #[must_use]
    pub fn function(from: Self, to: Self) -> Self {
        Self::Function { from: Box::new(from), to: Box::new(to) }
    }

    /// The number of arguments a term of this type takes before it yields
    /// something that is not a function: two for `Church → Church → Church`.
    #[must_use]
    pub fn arity(&self) -> usize {
        let mut arity = 0;
        let mut signature = self;
        while let Self::Function { to, .. } = signature {
            arity += 1;
            signature = to;
        }
        arity
    }

    /// Writes the signature. `position` says where it stands, which decides
    /// whether it needs parentheses. The recursion follows the nesting of the
    /// type, which is written by hand and therefore shallow.
    fn write(&self, formatter: &mut fmt::Formatter<'_>, position: Position) -> fmt::Result {
        let parenthesised = match self {
            Self::Parameter(_) => false,
            Self::Data { arguments, .. } => !arguments.is_empty() && position == Position::Operand,
            Self::Function { .. } => position != Position::Result,
        };
        if parenthesised {
            formatter.write_str("(")?;
        }
        match self {
            Self::Parameter(name) => write!(formatter, "{name}")?,
            Self::Data { name, arguments } => {
                formatter.write_str(name)?;
                for argument in arguments {
                    formatter.write_str(" ")?;
                    match argument {
                        SignatureArgument::Type(signature) => {
                            signature.write(formatter, Position::Operand)?;
                        }
                        SignatureArgument::Size(size) => write!(formatter, "{size}")?,
                        SignatureArgument::SizeParameter(name) => write!(formatter, "{name}")?,
                    }
                }
            }
            Self::Function { from, to } => {
                from.write(formatter, Position::Argument)?;
                formatter.write_str(" → ")?;
                to.write(formatter, Position::Result)?;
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
    /// After the name of a data type: anything but a single word needs
    /// them.
    Operand,
}

impl fmt::Display for Signature {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write(formatter, Position::Result)
    }
}

#[cfg(test)]
mod tests {
    use super::super::number::Binary;
    use super::super::{
        Boolean, Church, Comparison, Fixed, Function, List, Matrix, Optional, Pair, Parameter,
        TermType, Vector, Word,
    };
    use super::{ParameterName, Signature, SignatureArgument};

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
    fn sizes_are_written_after_the_types_they_belong_to() {
        assert_eq!(printed::<Vector<Binary, 4>>(), "Vector Binary 4");
        assert_eq!(printed::<Vector<List<Binary>, 0>>(), "Vector (List Binary) 0");
        assert_eq!(printed::<Matrix<Church, 2, 3>>(), "Vector (Vector Church 3) 2");
        assert_eq!(
            printed::<Function<Vector<Binary, 8>, Optional<Vector<Binary, 8>>>>(),
            "Vector Binary 8 → Optional (Vector Binary 8)"
        );
        assert_eq!(printed::<Function<Word<16>, Fixed<8>>>(), "Word 16 → Fixed 8");
        assert_eq!(printed::<List<Word<8>>>(), "List (Word 8)");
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
        assert_eq!(Signature::named("Church").arity(), 0);
        assert_eq!(<Function<Binary, Function<Binary, Binary>>>::signature().arity(), 2);
        assert_eq!(<Function<Function<Church, Church>, List<Church>>>::signature().arity(), 1);
    }

    #[test]
    fn a_signature_can_describe_a_type_this_crate_has_never_heard_of() {
        let key = Signature::named("Key");
        let table = Signature::data("Table", [key.clone().into(), SignatureArgument::Size(256)]);
        let lookup = Signature::function(table.clone(), Signature::function(key, table));
        assert_eq!(lookup.to_string(), "Table Key 256 → Key → Table Key 256");
        assert_eq!(
            Signature::data("Stack", [lookup.clone().into()]).to_string(),
            "Stack (Table Key 256 → Key → Table Key 256)"
        );
        assert_ne!(Signature::named("Key"), Signature::named("Table"));
        assert_ne!(
            Signature::data("Table", [SignatureArgument::Size(1)]),
            Signature::data("Table", [SignatureArgument::Size(2)])
        );
    }

    #[test]
    fn a_parameter_name_is_one_capital_letter() {
        assert_eq!(ParameterName::new('A').map(ParameterName::letter), Some('A'));
        assert_eq!(ParameterName::new('Z').map(ParameterName::letter), Some('Z'));
        for letter in ['a', '1', '_', 'É', ' ', 'λ'] {
            assert_eq!(ParameterName::new(letter), None, "{letter:?}");
        }
        assert_eq!(ParameterName::from_identifier("T"), ParameterName::new('T'));
        for identifier in ["", "t", "TT", "T1", "Élan", "_"] {
            assert_eq!(ParameterName::from_identifier(identifier), None, "{identifier:?}");
        }
        assert_eq!(ParameterName::new('Q').unwrap().to_string(), "Q");
    }
}
