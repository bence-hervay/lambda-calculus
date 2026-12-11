//! Printing the named notation.

use lambda_term::{Node, TermId, TermStore};

use super::names::NameSupply;
use crate::LambdaSymbol;

/// How a term is printed in the named notation.
#[derive(Clone, Copy, Default)]
pub struct PrintOptions<'context> {
    /// Names for the term's free variables, outermost first, as in
    /// [`ParseOptions::free_variables`](super::ParseOptions::free_variables).
    /// Free variables that reach past these names receive generated ones.
    pub free_variables: &'context [&'context str],
    /// How to write the lambda symbol.
    pub lambda: LambdaSymbol,
}

/// Prints a term with generated variable names.
///
/// Binders are named by how deeply they are nested (`a`, `b`, `c`, …), so two
/// alpha-equivalent terms print as the same text. The output parses back to
/// the same term.
///
/// The text is as large as the term written out as a tree, which sharing can
/// make exponentially larger than the stored graph.
#[must_use]
pub fn print(store: &TermStore, term: TermId) -> String {
    print_with(store, term, &PrintOptions::default())
}

/// Where a term stands, which decides whether it needs parentheses.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Position {
    /// At the top, or as the body of an abstraction: never parenthesised.
    Body,
    /// To the left of an argument: an abstraction needs parentheses.
    Function,
    /// To the right of a function: anything but a variable needs parentheses.
    Argument,
}

/// One pending piece of output.
enum Task {
    Print(TermId, Position),
    Write(&'static str),
    LeaveBinders(usize),
}

/// Prints a term as specified by `options`.
#[must_use]
pub fn print_with(store: &TermStore, term: TermId, options: &PrintOptions<'_>) -> String {
    let given = options.free_variables.len();
    let needed = store.free_depth(term).get() as usize;
    // Free variables beyond the given names get generated names, placed
    // outside the given ones.
    let generated_free = needed.saturating_sub(given);
    let mut supply = NameSupply::new(options.free_variables);
    let mut scope: Vec<String> = (0..generated_free)
        .map(|position| supply.name(position).to_owned())
        .chain(options.free_variables.iter().map(|&name| name.to_owned()))
        .collect();
    let free = scope.len();

    let mut output = String::new();
    let mut tasks = vec![Task::Print(term, Position::Body)];
    while let Some(task) = tasks.pop() {
        match task {
            Task::Write(text) => output.push_str(text),
            Task::LeaveBinders(count) => scope.truncate(scope.len() - count),
            Task::Print(term, position) => match store.node(term) {
                Node::Var(index) => {
                    let binder = scope.len() - 1 - index.get() as usize;
                    output.push_str(&scope[binder]);
                }
                Node::Abs(first_body) => {
                    if position != Position::Body {
                        output.push('(');
                        tasks.push(Task::Write(")"));
                    }
                    output.push_str(options.lambda.as_str());
                    let mut body = first_body;
                    let mut binders = 0;
                    loop {
                        if binders > 0 {
                            output.push(' ');
                        }
                        let name = supply.name(generated_free + scope.len() - free).to_owned();
                        output.push_str(&name);
                        scope.push(name);
                        binders += 1;
                        match store.node(body) {
                            Node::Abs(inner) => body = inner,
                            _ => break,
                        }
                    }
                    output.push_str(". ");
                    tasks.push(Task::LeaveBinders(binders));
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
