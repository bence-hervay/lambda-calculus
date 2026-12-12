//! The text form of a program: how a person writes one, and how one is
//! written down.
//!
//! ```text
//! # The factorial of n, into r.
//! variables n, r
//!
//! r := 1
//! while n != 0 {
//!     r := r * n
//!     n := n - 1
//! }
//! ```
//!
//! A program names its variables first: those that hold numbers after
//! `variables`, and those that hold [arrays](super::ArrayValue) after
//! `arrays`, in lines of either in any order. The first name is the
//! variable at position zero of the store, and a program without
//! variables leaves the lines out. Its commands follow, one after another,
//! each followed by a `;` if the writer likes: line breaks and blanks
//! only separate the words. A comment runs from `#` to the end of the
//! line.
//!
//! ```text
//! program     = { declaration } { command [ ";" ] }
//! declaration = ( "variables" | "arrays" ) name { "," name } [ ";" ]
//! command     = name ":=" expression
//!             | name "[" expression "]" ":=" expression
//!             | "if" test body [ "else" ( body | "if" … ) ]
//!             | "while" test body
//!             | "block" body
//!             | "leave" [ number ]
//!             | "skip"
//!             | body
//! body        = "{" { command [ ";" ] } "}"
//! test        = conjunction { "or" conjunction }
//! conjunction = negation { "and" negation }
//! negation    = "not" negation
//!             | ( "odd" | "even" ) "(" expression ")"
//!             | "(" test ")"
//!             | expression relation expression
//! relation    = "=" | "!=" | "<" | "<=" | ">" | ">="
//! expression  = term { ( "+" | "-" ) term }
//! term        = factor { ( "*" | "/" | "%" ) factor }
//! factor      = number | "-" number | name | name "[" expression "]"
//!             | ( "halve" | "double" ) "(" expression ")"
//!             | "(" expression ")"
//! ```
//!
//! * A name is a letter or `_` followed by letters, digits and `_`, and is
//!   none of the words of the grammar. A number is decimal digits; a minus
//!   sign before one makes it negative where the numbers are
//!   [integers](crate::typed::number::Signed).
//! * `x := e` [assigns](Command::Assign) the value of `e` to `x`, and
//!   `a[i] := e` [to the element](Command::AssignElement) of the array
//!   `a` at the index `i`; `a[i]` is that [element](Expression::Element),
//!   zero where none was given. A name that holds an array stands only
//!   before `[`, and one that holds a number never does. Braces
//!   around commands make them one; a body of none is
//!   [`skip`](Command::Skip), and `if` without `else` does nothing
//!   otherwise.
//! * `leave` ends the innermost [block](Command::Block) around it, and
//!   `leave n` the block `n` further out: `leave 0` is `leave`.
//! * The operators are those of [`Expression`]: `/` is the quotient and
//!   `%` the remainder, and the operators of a line group to the left,
//!   with `*`, `/` and `%` before `+` and `-`. A test binds `not` before
//!   `and` before `or`.
//! * `a != b` is `not a = b`, `even(e)` is `not odd(e)`, and `a > b` and
//!   `a >= b` are `b < a` and `b <= a`, which is how the program holds
//!   them. `≠`, `≤`, `≥`, `−`, `·` and `×` may stand for `!=`, `<=`,
//!   `>=`, `-` and `*`.
//!
//! [`parse`] reads a program and [`print`](fn@print) writes one. What it writes reads
//! back as the same program, except that a [sequence](Command::Sequence)
//! of fewer than two commands is read back as the command it holds, or
//! as `skip`, which mean the same.
//!
//! A program and a store to start on are all that
//! [`interpret`](super::interpret) and [`execute`](super::execute) need:
//!
//! ```
//! use lambda_library::StandardLibrary;
//! use lambda_library::components::control::imperative::{self, StepLimit, text};
//! use lambda_library::number::Natural;
//! use lambda_library::typed::number::Binary;
//! use lambda_reduce::Fuel;
//!
//! let source = "variables a, b, t\nwhile b != 0 { t := a % b; a := b; b := t }\n";
//! let program = text::parse::<Binary>(source)?;
//! let start = program.start([("a", Natural::from(1071_u64)), ("b", Natural::from(462_u64))])?;
//! let native = imperative::interpret(program.program(), &start, StepLimit::DEFAULT)?;
//! assert_eq!(native.store.values()[0].number(), Some(&Natural::from(21_u64)));
//!
//! let StandardLibrary { mut library, .. } = StandardLibrary::new();
//! let run = imperative::execute(program.program(), &mut library, &start, Fuel::DEFAULT)?;
//! assert_eq!(run.store, native.store);
//! assert_eq!(text::print(&program), "variables a, b, t\n\nwhile b != 0 {\n    t := a % b\n    a := b\n    b := t\n}\n");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod error;
mod lexer;
mod names;
mod parser;
mod printer;
#[cfg(test)]
mod tests;
mod values;

pub use self::error::{Expected, ParseError, ParseErrorKind};
pub use self::lexer::MAXIMUM_DIGITS;
pub use self::names::{InputError, NameError, NamedProgram, Names, WrongNumberOfNames};
pub use self::printer::{print, write};
pub use self::values::{NotAnArray, parse_array, print_array, write_array};

use super::arithmetic::Arithmetic;
#[cfg(doc)]
use super::syntax::{Command, Expression};
use crate::number::{Natural, NotANumber};

/// The program `source` spells, its numbers of the arithmetic `N`.
///
/// # Errors
///
/// Fails at the first place where the text is not a program, or names a
/// variable it has not named among its variables, or leaves a block it
/// is not in, or nests deeper than
/// [`MAXIMUM_NESTING`](super::MAXIMUM_NESTING); and if the text is longer
/// than 4 GiB.
pub fn parse<N: Arithmetic>(source: &str) -> Result<NamedProgram<N>, ParseError> {
    let tokens = lexer::tokens(source)?;
    parser::program(source, tokens)
}

/// `value` as a program writes it: in decimal, with a minus sign if it is
/// negative.
#[must_use]
pub fn print_value<N: Arithmetic>(value: &N::Value) -> String {
    let (negative, magnitude) = N::sign_and_magnitude(value);
    if negative { format!("-{magnitude}") } else { magnitude.to_string() }
}

/// The number `text` writes in decimal, with a minus sign if it is
/// negative: how a number is written in a program, or given to one.
///
/// # Errors
///
/// Fails if `text` is no such number, or is negative where the numbers
/// are natural.
pub fn parse_value<N: Arithmetic>(text: &str) -> Result<N::Value, NotANumber> {
    let integers = N::from_sign_and_magnitude(true, Natural::from(1_u64)).is_some();
    let expected = if integers { "whole number" } else { "natural number" };
    let wrong = || NotANumber { expected, given: text.to_owned() };
    let (negative, digits) = text.strip_prefix('-').map_or((false, text), |digits| (true, digits));
    let magnitude: Natural = digits.parse().map_err(|_| wrong())?;
    N::from_sign_and_magnitude(negative, magnitude).ok_or_else(wrong)
}
