//! Where a term stands in its text, and what that means for parentheses.

use lambda_term::Node;

/// Where a term stands, which decides whether it needs parentheses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Position {
    /// At the top, or as the body of an abstraction: never parenthesised.
    Body,
    /// To the left of an argument: an abstraction needs parentheses.
    Function,
    /// To the right of a function: anything but a variable needs parentheses.
    Argument,
}

/// The three kinds of term.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Shape {
    Variable,
    Abstraction,
    Application,
}

impl Shape {
    pub(crate) const fn of(node: Node) -> Self {
        match node {
            Node::Var(_) => Self::Variable,
            Node::Abs(_) => Self::Abstraction,
            Node::App(_, _) => Self::Application,
        }
    }

    /// Whether a term of this shape is written in parentheses at `position`.
    ///
    /// This is the grammar read backwards. An abstraction extends as far to
    /// the right as possible, so it is closed off wherever something may
    /// follow it; application associates to the left, so only an application
    /// that is an argument needs marking.
    pub(crate) const fn needs_parentheses(self, position: Position) -> bool {
        match (self, position) {
            (Self::Variable, Position::Body | Position::Function | Position::Argument)
            | (Self::Abstraction, Position::Body)
            | (Self::Application, Position::Body | Position::Function) => false,
            (Self::Abstraction, Position::Function | Position::Argument)
            | (Self::Application, Position::Argument) => true,
        }
    }
}

/// Opens a parenthesised term.
pub(crate) const OPEN: &str = "(";
/// Closes a parenthesised term.
pub(crate) const CLOSE: &str = ")";
/// Stands between a function and its argument.
pub(crate) const APPLY: &str = " ";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_three_placements_need_parentheses() {
        use Position::{Argument, Body, Function};
        use Shape::{Abstraction, Application, Variable};
        let parenthesised: Vec<(Shape, Position)> = [Variable, Abstraction, Application]
            .into_iter()
            .flat_map(|shape| [Body, Function, Argument].map(|position| (shape, position)))
            .filter(|&(shape, position)| shape.needs_parentheses(position))
            .collect();
        assert_eq!(
            parenthesised,
            [(Abstraction, Function), (Abstraction, Argument), (Application, Argument)]
        );
    }
}
