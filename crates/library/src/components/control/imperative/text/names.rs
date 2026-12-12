//! A program with the names of its variables.

use std::fmt;

use super::super::arithmetic::Arithmetic;
use super::super::syntax::Program;
use super::super::value::{Kind, SlotValue};
use super::lexer::{Keyword, continues_name, starts_name};
use crate::components::control::state::store::{StoreLayout, StoreValue, TupleTree, Variable};

/// The names of the variables of a program, the name of the variable at
/// each position in turn: distinct, each a letter or `_` followed by
/// letters, digits and `_`, and none a keyword of the language.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Names(Vec<String>);

impl Names {
    /// The names `names`, the first for the variable at position zero.
    ///
    /// # Errors
    ///
    /// Fails at the first name that is no name, is a keyword, or repeats
    /// one before it.
    pub fn new(names: Vec<String>) -> Result<Self, NameError> {
        for (position, name) in names.iter().enumerate() {
            let mut characters = name.chars();
            let well_formed =
                characters.next().is_some_and(starts_name) && characters.all(continues_name);
            if !well_formed {
                return Err(NameError::NotAName(name.clone()));
            }
            if Keyword::of(name).is_some() {
                return Err(NameError::Keyword(name.clone()));
            }
            if names[..position].contains(name) {
                return Err(NameError::Twice(name.clone()));
            }
        }
        Ok(Self(names))
    }

    /// `v0`, `v1`, … for `count` variables: the names a program without
    /// names of its own is written with.
    #[must_use]
    pub fn numbered(count: usize) -> Self {
        Self((0..count).map(|position| format!("v{position}")).collect())
    }

    /// The number of names.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether there are none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The name of `variable`, if there is one.
    #[must_use]
    pub fn name(&self, variable: Variable) -> Option<&str> {
        self.0.get(variable.position()).map(String::as_str)
    }

    /// The variable called `name`, if one is.
    #[must_use]
    pub fn variable(&self, name: &str) -> Option<Variable> {
        self.0.iter().position(|candidate| candidate == name).map(Variable::new)
    }

    /// The names, in the order of the variables.
    pub fn iter(&self) -> impl Iterator<Item = &str> {
        self.0.iter().map(String::as_str)
    }
}

/// Why a string is not the name of a variable.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum NameError {
    /// It does not start with a letter or `_`, or has a character that is
    /// no letter, digit or `_`.
    NotAName(String),
    /// It is a keyword of the language.
    Keyword(String),
    /// It is the name of a variable before it.
    Twice(String),
}

impl fmt::Display for NameError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotAName(name) => write!(
                formatter,
                "{name:?} is no name: a name is a letter or `_` and then letters, digits and `_`"
            ),
            Self::Keyword(name) => write!(formatter, "`{name}` is a keyword of the language"),
            Self::Twice(name) => write!(formatter, "the name `{name}` is given twice"),
        }
    }
}

impl std::error::Error for NameError {}

/// A program with a name for each of its variables: what the
/// [text form](super) reads and writes.
pub struct NamedProgram<N: Arithmetic> {
    program: Program<N, TupleTree>,
    names: Names,
}

impl<N: Arithmetic> NamedProgram<N> {
    /// `program`, with its variables called `names`.
    ///
    /// # Errors
    ///
    /// Fails unless there is one name for every variable.
    pub fn new(program: Program<N, TupleTree>, names: Names) -> Result<Self, WrongNumberOfNames> {
        let variables = program.layout().variables();
        if names.len() == variables {
            Ok(Self { program, names })
        } else {
            Err(WrongNumberOfNames { names: names.len(), variables })
        }
    }

    /// `program`, with its variables called `v0`, `v1`, ….
    #[must_use]
    pub fn numbered(program: Program<N, TupleTree>) -> Self {
        let names = Names::numbered(program.layout().variables());
        Self { program, names }
    }

    /// The program.
    #[must_use]
    pub const fn program(&self) -> &Program<N, TupleTree> {
        &self.program
    }

    /// The names of its variables.
    #[must_use]
    pub const fn names(&self) -> &Names {
        &self.names
    }

    /// The store to start the program on: each variable named in `inputs`
    /// holds the value given, a number or an array, and every other holds
    /// zero or the array of no elements.
    ///
    /// # Errors
    ///
    /// Fails at the first name that is no variable of the program, that is
    /// given a value twice, or that is given a number where it holds an
    /// array or the reverse.
    pub fn start<'name, V: Into<SlotValue<N::Value>>>(
        &self,
        inputs: impl IntoIterator<Item = (&'name str, V)>,
    ) -> Result<StoreValue<SlotValue<N::Value>, TupleTree>, InputError> {
        let layout = *self.program.layout();
        let kinds = self.program.kinds();
        let mut values: Vec<Option<SlotValue<N::Value>>> = vec![None; layout.variables()];
        for (name, value) in inputs {
            let variable = self
                .names
                .variable(name)
                .ok_or_else(|| InputError::NoSuchVariable(name.to_owned()))?;
            let value = value.into();
            let holds = kinds[variable.position()];
            if value.kind() != holds {
                let given = value.kind();
                return Err(InputError::WrongKind { name: name.to_owned(), holds, given });
            }
            let place = &mut values[variable.position()];
            if place.is_some() {
                return Err(InputError::Twice(name.to_owned()));
            }
            *place = Some(value);
        }
        let values = values
            .into_iter()
            .zip(kinds)
            .map(|(value, kind)| value.unwrap_or_else(|| SlotValue::empty(*kind)))
            .collect();
        Ok(StoreValue::new(layout, values).expect("a value for every variable"))
    }
}

impl<N: Arithmetic> Clone for NamedProgram<N> {
    fn clone(&self) -> Self {
        Self { program: self.program.clone(), names: self.names.clone() }
    }
}

impl<N: Arithmetic> PartialEq for NamedProgram<N> {
    fn eq(&self, other: &Self) -> bool {
        self.program == other.program && self.names == other.names
    }
}

impl<N: Arithmetic> fmt::Debug for NamedProgram<N> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NamedProgram")
            .field("program", &self.program)
            .field("names", &self.names)
            .finish()
    }
}

/// The program in its text form, as [`print`](fn@super::print) writes it.
impl<N: Arithmetic> fmt::Display for NamedProgram<N> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        super::printer::write(self, formatter)
    }
}

/// A program was to be given a number of names other than its number of
/// variables.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct WrongNumberOfNames {
    /// The names given.
    pub names: usize,
    /// The variables of the program.
    pub variables: usize,
}

impl fmt::Display for WrongNumberOfNames {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "a program of {} variable(s) cannot be given {} name(s)",
            self.variables, self.names
        )
    }
}

impl std::error::Error for WrongNumberOfNames {}

/// Why the inputs of a program are not a store to start it on.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum InputError {
    /// A value is given for a name that no variable has.
    NoSuchVariable(String),
    /// Two values are given for one variable.
    Twice(String),
    /// A number is given for a variable that holds an array, or the
    /// reverse.
    WrongKind {
        /// The name of the variable.
        name: String,
        /// What it holds.
        holds: Kind,
        /// What it is given.
        given: Kind,
    },
}

impl fmt::Display for InputError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoSuchVariable(name) => write!(formatter, "the program has no variable `{name}`"),
            Self::Twice(name) => write!(formatter, "`{name}` is given a value twice"),
            Self::WrongKind { name, holds, given } => write!(
                formatter,
                "`{name}` holds {}, and is given {}",
                holds.described(),
                given.described()
            ),
        }
    }
}

impl std::error::Error for InputError {}
