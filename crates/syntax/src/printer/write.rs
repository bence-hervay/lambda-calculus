//! Writing a term: a walk over the term as a tree.

use lambda_term::{Node, TermId, TermStore};

use super::notation::Notation;
use super::position::{APPLY, CLOSE, OPEN, Position, Shape};
use super::sink::Sink;

/// One pending piece of output.
enum Task {
    /// Write a term that stands at a position.
    Print(TermId, Position),
    /// Write what separates a function from its argument.
    Apply,
    /// Close a parenthesis.
    Close,
    /// Leave the scope of this many binders.
    Leave(u32),
}

/// Writes `term` to `sink` in the given notation.
///
/// The walk keeps its own stack, so the nesting of the term costs heap and
/// not host stack. It visits the term as a tree: the work, like the output,
/// is as large as the tree.
pub(crate) fn write<N: Notation, S: Sink>(
    store: &TermStore,
    term: TermId,
    notation: &mut N,
    sink: &mut S,
) -> Result<(), S::Error> {
    let punctuation = notation.punctuation();
    // The level the next binder receives: the depth of the scope so far.
    let mut level = notation.outermost_level();
    let mut tasks = vec![Task::Print(term, Position::Body)];
    while let Some(task) = tasks.pop() {
        match task {
            Task::Apply => sink.text(APPLY)?,
            Task::Close => sink.text(CLOSE)?,
            Task::Leave(binders) => level = level.outwards(binders),
            Task::Print(term, position) => {
                let node = store.node(term);
                if Shape::of(node).needs_parentheses(position) {
                    sink.text(OPEN)?;
                    tasks.push(Task::Close);
                }
                match node {
                    Node::Var(index) => {
                        notation.write_variable(index, level.of_variable(index), sink)?;
                    }
                    Node::Abs(first_body) => {
                        sink.text(punctuation.lambda)?;
                        // Directly nested abstractions share one lambda.
                        let mut body = first_body;
                        let mut binders = 0;
                        loop {
                            if binders > 0 {
                                sink.text(punctuation.between_binders)?;
                            }
                            notation.write_binder(level, sink)?;
                            level = level.inwards(1);
                            binders += 1;
                            match store.node(body) {
                                Node::Abs(inner) => body = inner,
                                Node::Var(_) | Node::App(_, _) => break,
                            }
                        }
                        sink.text(punctuation.before_body)?;
                        tasks.push(Task::Leave(binders));
                        tasks.push(Task::Print(body, Position::Body));
                    }
                    Node::App(function, argument) => {
                        tasks.push(Task::Print(argument, Position::Argument));
                        tasks.push(Task::Apply);
                        tasks.push(Task::Print(function, Position::Function));
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pending_piece_of_output_is_one_word() {
        // The stack of pending pieces is as deep as the term, so its entries
        // should stay small.
        assert!(size_of::<Task>() <= 8);
    }
}
