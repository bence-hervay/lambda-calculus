use lambda_reduce::Fuel;
use lambda_syntax::Span;
use proptest::prelude::*;

use super::lexer::tokens_within;
use super::*;
use crate::StandardLibrary;
use crate::components::control::imperative::{
    ArrayValue, BlockIndex, Command, ExecuteError, Expression, Kind, MAXIMUM_NESTING, Program,
    ProgramError, SlotValue, StepLimit, Test, execute, interpret, programs,
};
use crate::components::control::state::store::{TupleTree, Variable};
use crate::library::{Library, NormalizeError};
use crate::number::{Integer, Natural};
use crate::typed::number::{Binary, Signed};

mod malformed;
mod nesting;
mod printing;
mod reading;
mod running;

/// The error `source` fails with, natural numbers.
fn error(source: &str) -> ParseError {
    parse::<Binary>(source).expect_err("the text is no program")
}

/// What kind of error `source` fails with, and the text of its span.
fn failure(source: &str) -> (ParseErrorKind, &str) {
    let error = error(source);
    (error.kind, error.span.text(source))
}

/// [`failure`] for a source made on the spot.
fn failure_of(source: &str) -> (ParseErrorKind, String) {
    let (kind, text) = failure(source);
    (kind, text.to_owned())
}

fn expected(what: Expected) -> ParseErrorKind {
    ParseErrorKind::Expected(what)
}

/// The body of the program `source`, natural numbers.
fn body(source: &str) -> Command<Binary> {
    parse::<Binary>(source).expect("a program").program().body().clone()
}

fn variable(position: usize) -> Variable {
    Variable::new(position)
}

fn read(position: usize) -> Expression<Binary> {
    Expression::read(variable(position))
}

fn number(value: u64) -> Expression<Binary> {
    Expression::natural(Natural::from(value))
}
