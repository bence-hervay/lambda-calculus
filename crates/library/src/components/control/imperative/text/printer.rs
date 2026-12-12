//! Writing a program as text that reads back as the same program.
//!
//! The walk recurses on how deeply the program nests, which
//! [`Program::new`](super::super::Program::new) bounds by
//! [`MAXIMUM_NESTING`](super::super::MAXIMUM_NESTING).

use std::fmt::{self, Write};

use super::super::arithmetic::Arithmetic;
use super::super::syntax::{Command, Expression, Operator, Relation, Test, UnaryOperator};
use super::super::value::Kind;
use super::names::{NamedProgram, Names};
use crate::components::control::state::store::Variable;

/// The program as text, as [`write`](fn@write) writes it.
#[must_use]
pub fn print<N: Arithmetic>(program: &NamedProgram<N>) -> String {
    program.to_string()
}

/// Writes the program as text: the variables after `variables` and the
/// arrays after `arrays`, a line for every run of either in the order of
/// the store, and then a command a line, the body of a command in braces
/// and indented by four spaces. Parentheses stand only where the
/// precedence of the operators needs them, and the text
/// [parses](super::parse) to the same program.
///
/// # Errors
///
/// Fails if the writer does.
pub fn write<N: Arithmetic>(program: &NamedProgram<N>, out: &mut impl Write) -> fmt::Result {
    let names = program.names();
    let kinds = program.program().kinds();
    let mut declared = None;
    for (name, kind) in names.iter().zip(kinds) {
        if declared == Some(*kind) {
            out.write_str(", ")?;
        } else {
            if declared.is_some() {
                out.write_char('\n')?;
            }
            out.write_str(match kind {
                Kind::Number => "variables ",
                Kind::Array => "arrays ",
            })?;
            declared = Some(*kind);
        }
        out.write_str(name)?;
    }
    if declared.is_some() {
        out.write_char('\n')?;
    }
    // The commands of the body, one a line: those of a sequence of two or
    // more, or the body alone; none for `skip`.
    let mut body = program.program().body();
    let commands = loop {
        match body {
            Command::Skip => break &[][..],
            Command::Sequence(commands) if commands.len() == 1 => body = &commands[0],
            Command::Sequence(commands) => break commands.as_slice(),
            command => break std::slice::from_ref(command),
        }
    };
    if commands.is_empty() {
        return Ok(());
    }
    if !names.is_empty() {
        out.write_char('\n')?;
    }
    let mut printer = Printer { names, out };
    for command in commands {
        printer.command(command, 0)?;
        printer.out.write_char('\n')?;
    }
    Ok(())
}

/// How tightly an operator or a test binds: the higher, the tighter.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Precedence {
    Or,
    And,
    Sum,
    Product,
    Atom,
}

/// The precedence of an expression.
const fn expression_precedence<N: Arithmetic>(expression: &Expression<N>) -> Precedence {
    match expression {
        Expression::Operation(Operator::Add | Operator::Subtract, ..) => Precedence::Sum,
        Expression::Operation(..) => Precedence::Product,
        Expression::Constant(_)
        | Expression::Read(_)
        | Expression::Element(..)
        | Expression::Unary(..) => Precedence::Atom,
    }
}

/// The precedence of a test.
const fn test_precedence<N: Arithmetic>(test: &Test<N>) -> Precedence {
    match test {
        Test::Or(..) => Precedence::Or,
        Test::And(..) => Precedence::And,
        Test::Compare(..) | Test::Odd(_) | Test::Not(_) => Precedence::Atom,
    }
}

/// Writes the parts of a program.
struct Printer<'program, W> {
    names: &'program Names,
    out: &'program mut W,
}

impl<W: Write> Printer<'_, W> {
    /// Four spaces for every level.
    fn indent(&mut self, level: usize) -> fmt::Result {
        for _ in 0..level {
            self.out.write_str("    ")?;
        }
        Ok(())
    }

    /// The name of a variable.
    fn name(&mut self, variable: Variable) -> fmt::Result {
        let name = self.names.name(variable).ok_or(fmt::Error)?;
        self.out.write_str(name)
    }

    /// A command, starting where the line is and ending without a line
    /// break; the lines inside it are indented one level more than
    /// `level`.
    fn command<N: Arithmetic>(&mut self, command: &Command<N>, level: usize) -> fmt::Result {
        match command {
            Command::Skip => self.out.write_str("skip"),
            Command::Assign(variable, expression) => {
                self.name(*variable)?;
                self.out.write_str(" := ")?;
                self.expression(expression, Precedence::Or)
            }
            Command::AssignElement(array, index, expression) => {
                self.element(*array, index)?;
                self.out.write_str(" := ")?;
                self.expression(expression, Precedence::Or)
            }
            Command::Sequence(commands) => self.braces(commands, level),
            Command::If(test, then, otherwise) => {
                self.out.write_str("if ")?;
                self.test(test, Precedence::Or)?;
                self.out.write_char(' ')?;
                self.body(then, level)?;
                match &**otherwise {
                    Command::Skip => Ok(()),
                    nested @ Command::If(..) => {
                        self.out.write_str(" else ")?;
                        self.command(nested, level)
                    }
                    otherwise => {
                        self.out.write_str(" else ")?;
                        self.body(otherwise, level)
                    }
                }
            }
            Command::While(test, body) => {
                self.out.write_str("while ")?;
                self.test(test, Precedence::Or)?;
                self.out.write_char(' ')?;
                self.body(body, level)
            }
            Command::Block(body) => {
                self.out.write_str("block ")?;
                self.body(body, level)
            }
            Command::Leave(block) => match block.get() {
                0 => self.out.write_str("leave"),
                blocks => write!(self.out, "leave {blocks}"),
            },
        }
    }

    /// The body of a command: `skip` is `{}`, the commands of a sequence
    /// stand one a line, and any other command stands alone. A sequence of
    /// one command is written as that command.
    fn body<N: Arithmetic>(&mut self, body: &Command<N>, level: usize) -> fmt::Result {
        match body {
            Command::Skip => self.out.write_str("{}"),
            Command::Sequence(commands) if commands.len() == 1 => self.body(&commands[0], level),
            Command::Sequence(commands) => self.braces(commands, level),
            command => self.braces(std::slice::from_ref(command), level),
        }
    }

    /// Commands in braces, one a line.
    fn braces<N: Arithmetic>(&mut self, commands: &[Command<N>], level: usize) -> fmt::Result {
        if commands.is_empty() {
            return self.out.write_str("{}");
        }
        self.out.write_str("{\n")?;
        for command in commands {
            self.indent(level + 1)?;
            self.command(command, level + 1)?;
            self.out.write_char('\n')?;
        }
        self.indent(level)?;
        self.out.write_char('}')
    }

    /// A test, in parentheses if it binds less tightly than `context`.
    fn test<N: Arithmetic>(&mut self, test: &Test<N>, context: Precedence) -> fmt::Result {
        let parenthesised = test_precedence(test) < context;
        if parenthesised {
            self.out.write_char('(')?;
        }
        match test {
            Test::Or(first, second) => {
                self.test(first, Precedence::Or)?;
                self.out.write_str(" or ")?;
                self.test(second, Precedence::And)?;
            }
            Test::And(first, second) => {
                self.test(first, Precedence::And)?;
                self.out.write_str(" and ")?;
                self.test(second, Precedence::Atom)?;
            }
            Test::Compare(relation, left, right) => {
                self.comparison(left, relation_symbol(*relation), right)?;
            }
            Test::Odd(value) => self.call("odd", value)?,
            Test::Not(negated) => match &**negated {
                Test::Compare(Relation::Equal, left, right) => {
                    self.comparison(left, "!=", right)?;
                }
                Test::Odd(value) => self.call("even", value)?,
                negated => {
                    self.out.write_str("not ")?;
                    self.test(negated, Precedence::Atom)?;
                }
            },
        }
        if parenthesised {
            self.out.write_char(')')?;
        }
        Ok(())
    }

    /// `left symbol right`.
    fn comparison<N: Arithmetic>(
        &mut self,
        left: &Expression<N>,
        symbol: &str,
        right: &Expression<N>,
    ) -> fmt::Result {
        self.expression(left, Precedence::Or)?;
        write!(self.out, " {symbol} ")?;
        self.expression(right, Precedence::Or)
    }

    /// `array[index]`.
    fn element<N: Arithmetic>(&mut self, array: Variable, index: &Expression<N>) -> fmt::Result {
        self.name(array)?;
        self.out.write_char('[')?;
        self.expression(index, Precedence::Or)?;
        self.out.write_char(']')
    }

    /// `function(argument)`.
    fn call<N: Arithmetic>(&mut self, function: &str, argument: &Expression<N>) -> fmt::Result {
        write!(self.out, "{function}(")?;
        self.expression(argument, Precedence::Or)?;
        self.out.write_char(')')
    }

    /// An expression, in parentheses if it binds less tightly than
    /// `context`.
    fn expression<N: Arithmetic>(
        &mut self,
        expression: &Expression<N>,
        context: Precedence,
    ) -> fmt::Result {
        let precedence = expression_precedence(expression);
        let parenthesised = precedence < context;
        if parenthesised {
            self.out.write_char('(')?;
        }
        match expression {
            Expression::Constant(value) => {
                let (negative, magnitude) = N::sign_and_magnitude(value);
                if negative {
                    self.out.write_char('-')?;
                }
                write!(self.out, "{magnitude}")?;
            }
            Expression::Read(variable) => self.name(*variable)?,
            Expression::Element(array, index) => self.element(*array, index)?,
            Expression::Operation(operator, left, right) => {
                // Left-associative: an operand of the same precedence
                // needs parentheses on the right only.
                let tighter = if precedence == Precedence::Sum {
                    Precedence::Product
                } else {
                    Precedence::Atom
                };
                self.expression(left, precedence)?;
                write!(self.out, " {} ", operator_symbol(*operator))?;
                self.expression(right, tighter)?;
            }
            Expression::Unary(operator, operand) => {
                let function = match operator {
                    UnaryOperator::Halve => "halve",
                    UnaryOperator::Double => "double",
                };
                self.call(function, operand)?;
            }
        }
        if parenthesised {
            self.out.write_char(')')?;
        }
        Ok(())
    }
}

/// How an operator is written.
const fn operator_symbol(operator: Operator) -> &'static str {
    match operator {
        Operator::Add => "+",
        Operator::Subtract => "-",
        Operator::Multiply => "*",
        Operator::Quotient => "/",
        Operator::Remainder => "%",
    }
}

/// How a relation is written.
const fn relation_symbol(relation: Relation) -> &'static str {
    match relation {
        Relation::Equal => "=",
        Relation::Less => "<",
        Relation::LessOrEqual => "<=",
    }
}
