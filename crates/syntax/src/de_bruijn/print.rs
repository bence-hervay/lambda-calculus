//! Printing the de Bruijn notation.

use std::fmt::Write as _;

use lambda_term::{Node, TermId, TermStore};

use super::IndexBase;
use crate::LambdaSymbol;

/// How a term is printed in the de Bruijn notation.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct PrintOptions {
    /// The number that denotes the innermost binder.
    pub base: IndexBase,
    /// How to write the lambda symbol.
    pub lambda: LambdaSymbol,
}

/// Prints a term with the given index base. The output parses back to the
/// same term.
///
/// The text is as large as the term written out as a tree.
#[must_use]
pub fn print(store: &TermStore, term: TermId, base: IndexBase) -> String {
    print_with(store, term, &PrintOptions { base, lambda: LambdaSymbol::default() })
}

/// Where a term stands, which decides whether it needs parentheses.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Position {
    Body,
    Function,
    Argument,
}

/// One pending piece of output.
enum Task {
    Print(TermId, Position),
    Write(&'static str),
}

/// Prints a term as specified by `options`.
#[must_use]
pub fn print_with(store: &TermStore, term: TermId, options: &PrintOptions) -> String {
    let mut output = String::new();
    let mut tasks = vec![Task::Print(term, Position::Body)];
    while let Some(task) = tasks.pop() {
        match task {
            Task::Write(text) => output.push_str(text),
            Task::Print(term, position) => match store.node(term) {
                Node::Var(index) => {
                    let written = u64::from(index.get()) + u64::from(options.base.offset());
                    write!(output, "{written}").expect("writing to a string cannot fail");
                }
                Node::Abs(body) => {
                    if position != Position::Body {
                        output.push('(');
                        tasks.push(Task::Write(")"));
                    }
                    output.push_str(options.lambda.as_str());
                    output.push(' ');
                    tasks.push(Task::Print(body, Position::Body));
                }
                Node::App(function, argument) => {
                    if position == Position::Argument {
                        output.push('(');
                        tasks.push(Task::Write(")"));
                    }
                    tasks.push(Task::Print(argument, Position::Argument));
                    tasks.push(Task::Write(" "));
                    tasks.push(Task::Print(function, Position::Function));
                }
            },
        }
    }
    output
}
