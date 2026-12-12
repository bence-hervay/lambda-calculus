//! Reading the text of a program.
//!
//! The parser descends recursively, one level for every bracket (round or
//! square), `not`, body and `else if` it is inside, and refuses to go deeper than
//! [`MAXIMUM_NESTING`]. It works out the depth of what it builds as it
//! goes, so that it refuses a program [`Program::new`] would refuse, and
//! says where.

use std::marker::PhantomData;

use lambda_syntax::Span;

use super::super::arithmetic::Arithmetic;
use super::super::syntax::{
    BlockIndex, Command, Expression, MAXIMUM_NESTING, Operator, Program, Relation, Test,
    UnaryOperator,
};
use super::super::value::Kind;
use super::error::{Expected, ParseError, ParseErrorKind};
use super::lexer::{Keyword, Token, TokenKind};
use super::names::{NamedProgram, Names};
use crate::components::control::state::store::{TupleTree, Variable};
use crate::number::Natural;

/// The program the tokens of `source` spell.
pub(super) fn program<N: Arithmetic>(
    source: &str,
    tokens: Vec<Token>,
) -> Result<NamedProgram<N>, ParseError> {
    let tests = parenthesised_tests(&tokens);
    let mut parser = Parser {
        source,
        tokens,
        tests,
        position: 0,
        names: Vec::new(),
        kinds: Vec::new(),
        blocks: 0,
        nesting: 0,
        arithmetic: PhantomData,
    };
    parser.program()
}

/// For every token, whether it is a `(` around a test rather than an
/// expression: whether a relation or a word of a test stands anywhere
/// before its `)`, since an expression contains no test.
fn parenthesised_tests(tokens: &[Token]) -> Vec<bool> {
    let mut tests = vec![false; tokens.len()];
    let mut open: Vec<usize> = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        match token.kind {
            TokenKind::OpenParenthesis => open.push(index),
            TokenKind::CloseParenthesis => {
                // A test inside a test makes the outer one a test too.
                let closed = open.pop();
                if let (Some(closed), Some(&outer)) = (closed, open.last()) {
                    tests[outer] |= tests[closed];
                }
            }
            TokenKind::Equal
            | TokenKind::NotEqual
            | TokenKind::Less
            | TokenKind::LessOrEqual
            | TokenKind::Greater
            | TokenKind::GreaterOrEqual
            | TokenKind::Keyword(
                Keyword::And | Keyword::Or | Keyword::Not | Keyword::Odd | Keyword::Even,
            ) => {
                if let Some(&innermost) = open.last() {
                    tests[innermost] = true;
                }
            }
            _ => {}
        }
    }
    tests
}

/// How deep a part of a program goes: the levels from its root to its
/// deepest node, the root counted, as [`Program::new`] counts them.
#[derive(Clone, Copy)]
struct Height(usize);

impl Height {
    const LEAF: Self = Self(1);
}

/// Reads one program.
struct Parser<'source, N> {
    source: &'source str,
    tokens: Vec<Token>,
    /// Which `(` open a test.
    tests: Vec<bool>,
    /// The token to read next.
    position: usize,
    /// The variables, in order.
    names: Vec<String>,
    /// What each variable holds.
    kinds: Vec<Kind>,
    /// The blocks around the command being read.
    blocks: u32,
    /// The brackets, `not`s, bodies and `else if`s around the token being
    /// read.
    nesting: usize,
    arithmetic: PhantomData<fn() -> N>,
}

/// A part of a program and how deep it goes.
type Part<T> = (T, Height);

impl<N: Arithmetic> Parser<'_, N> {
    fn program(&mut self) -> Result<NamedProgram<N>, ParseError> {
        loop {
            let kind = match self.peek() {
                TokenKind::Keyword(Keyword::Variables) => Kind::Number,
                TokenKind::Keyword(Keyword::Arrays) => Kind::Array,
                _ => break,
            };
            self.advance();
            self.declarations(kind)?;
        }
        let commands = self.commands(None)?;
        let end = self.current().span;
        let (body, _) = self.sequence(commands, end)?;
        let names = Names::new(std::mem::take(&mut self.names))
            .expect("the parser reads names that Names accepts");
        let kinds = std::mem::take(&mut self.kinds);
        let program = Program::checked(TupleTree::new(names.len()), kinds, body);
        Ok(NamedProgram::new(program, names).expect("a name for every variable"))
    }

    /// The names after `variables` or `arrays`, separated by commas, and an
    /// optional `;`: variables that hold what `kind` says.
    fn declarations(&mut self, kind: Kind) -> Result<(), ParseError> {
        loop {
            let token = self.current();
            if token.kind != TokenKind::Name {
                return Err(self.expected(Expected::Name));
            }
            let name = self.text(token.span);
            if self.names.iter().any(|known| known == name) {
                let kind = ParseErrorKind::DuplicateVariable(name.to_owned());
                return Err(ParseError::new(kind, token.span));
            }
            self.names.push(name.to_owned());
            self.kinds.push(kind);
            self.advance();
            if self.peek() != TokenKind::Comma {
                break;
            }
            self.advance();
        }
        if self.peek() == TokenKind::Semicolon {
            self.advance();
        }
        Ok(())
    }

    /// Commands, each followed by an optional `;`, up to the end of the
    /// text, or up to and including the `}` of the `{` at `open`.
    fn commands(&mut self, open: Option<Span>) -> Result<Vec<Part<Command<N>>>, ParseError> {
        let mut commands = Vec::new();
        loop {
            match (self.peek(), open) {
                (TokenKind::End, None) => return Ok(commands),
                (TokenKind::End, Some(open)) => {
                    return Err(ParseError::new(ParseErrorKind::UnclosedBrace, open));
                }
                (TokenKind::CloseBrace, Some(_)) => {
                    self.advance();
                    return Ok(commands);
                }
                _ => {}
            }
            commands.push(self.command()?);
            if self.peek() == TokenKind::Semicolon {
                self.advance();
            }
        }
    }

    /// The command that `commands` stand for: [`Command::Skip`] for none,
    /// the command itself for one, and their sequence for more. `at` is
    /// where the commands are.
    fn sequence(
        &self,
        mut commands: Vec<Part<Command<N>>>,
        at: Span,
    ) -> Result<Part<Command<N>>, ParseError> {
        match commands.len() {
            0 => Ok((Command::Skip, Height::LEAF)),
            1 => Ok(commands.pop().expect("one command")),
            _ => {
                let height = self.above(commands.iter().map(|(_, height)| *height), at)?;
                Ok((
                    Command::Sequence(commands.into_iter().map(|(command, _)| command).collect()),
                    height,
                ))
            }
        }
    }

    fn command(&mut self) -> Result<Part<Command<N>>, ParseError> {
        let token = self.current();
        match token.kind {
            TokenKind::Name => {
                let variable = self.variable(token)?;
                self.advance();
                let index = if self.peek() == TokenKind::OpenBracket {
                    self.used_as(token, variable, Kind::Array)?;
                    Some(self.index()?)
                } else {
                    self.used_as(token, variable, Kind::Number)?;
                    None
                };
                let assign = self.current();
                if assign.kind != TokenKind::Assign {
                    return Err(self.expected(Expected::Assign));
                }
                self.advance();
                let (value, value_height) = self.expression()?;
                match index {
                    None => {
                        let height = self.above([value_height], assign.span)?;
                        Ok((Command::Assign(variable, value), height))
                    }
                    Some((index, index_height)) => {
                        let height = self.above([index_height, value_height], assign.span)?;
                        Ok((Command::AssignElement(variable, index, value), height))
                    }
                }
            }
            TokenKind::Keyword(Keyword::If) => self.conditional(),
            TokenKind::Keyword(Keyword::While) => {
                self.advance();
                let (test, test_height) = self.test()?;
                let (body, body_height) = self.body()?;
                let height = self.above([test_height, body_height], token.span)?;
                Ok((Command::While(test, Box::new(body)), height))
            }
            TokenKind::Keyword(Keyword::Block) => {
                self.advance();
                self.blocks += 1;
                let (body, body_height) = self.body()?;
                self.blocks -= 1;
                let height = self.above([body_height], token.span)?;
                Ok((Command::Block(Box::new(body)), height))
            }
            TokenKind::Keyword(Keyword::Leave) => {
                self.advance();
                let (block, span) = if self.peek() == TokenKind::Number {
                    let number = self.current();
                    self.advance();
                    (self.natural(number.span), Span::new(token.span.start, number.span.end))
                } else {
                    (Natural::zero(), token.span)
                };
                let index = u32::try_from(&block).ok().filter(|&index| index < self.blocks);
                let Some(index) = index else {
                    let kind = ParseErrorKind::LeavesOutside { block, blocks: self.blocks };
                    return Err(ParseError::new(kind, span));
                };
                Ok((Command::Leave(BlockIndex::new(index)), Height::LEAF))
            }
            TokenKind::Keyword(Keyword::Skip) => {
                self.advance();
                Ok((Command::Skip, Height::LEAF))
            }
            TokenKind::OpenBrace => self.body(),
            _ => Err(self.expected(Expected::Command)),
        }
    }

    /// `if test body`, then `else body` or `else if …`, or neither.
    fn conditional(&mut self) -> Result<Part<Command<N>>, ParseError> {
        let keyword = self.current().span;
        self.advance();
        let (test, test_height) = self.test()?;
        let (then, then_height) = self.body()?;
        let (otherwise, otherwise_height) = if self.peek() == TokenKind::Keyword(Keyword::Else) {
            self.advance();
            if self.peek() == TokenKind::Keyword(Keyword::If) {
                let nested = self.current().span;
                self.enter(nested)?;
                let otherwise = self.conditional()?;
                self.nesting -= 1;
                otherwise
            } else {
                self.body()?
            }
        } else {
            (Command::Skip, Height::LEAF)
        };
        let height = self.above([test_height, then_height, otherwise_height], keyword)?;
        Ok((Command::If(test, Box::new(then), Box::new(otherwise)), height))
    }

    /// `{`, commands, `}`.
    fn body(&mut self) -> Result<Part<Command<N>>, ParseError> {
        let open = self.current();
        if open.kind != TokenKind::OpenBrace {
            return Err(self.expected(Expected::Body));
        }
        self.advance();
        self.enter(open.span)?;
        let commands = self.commands(Some(open.span))?;
        self.nesting -= 1;
        self.sequence(commands, open.span)
    }

    /// Tests joined by `or`, which binds least and groups to the left.
    fn test(&mut self) -> Result<Part<Test<N>>, ParseError> {
        let (mut test, mut height) = self.conjunction()?;
        while self.peek() == TokenKind::Keyword(Keyword::Or) {
            let or = self.current().span;
            self.advance();
            let (second, second_height) = self.conjunction()?;
            height = self.above([height, second_height], or)?;
            test = Test::Or(Box::new(test), Box::new(second));
        }
        Ok((test, height))
    }

    /// Tests joined by `and`, grouped to the left.
    fn conjunction(&mut self) -> Result<Part<Test<N>>, ParseError> {
        let (mut test, mut height) = self.negation()?;
        while self.peek() == TokenKind::Keyword(Keyword::And) {
            let and = self.current().span;
            self.advance();
            let (second, second_height) = self.negation()?;
            height = self.above([height, second_height], and)?;
            test = Test::And(Box::new(test), Box::new(second));
        }
        Ok((test, height))
    }

    /// `not` before a test, or a test that needs no `not`.
    fn negation(&mut self) -> Result<Part<Test<N>>, ParseError> {
        let token = self.current();
        if token.kind != TokenKind::Keyword(Keyword::Not) {
            return self.simple_test();
        }
        self.advance();
        self.enter(token.span)?;
        let (negated, negated_height) = self.negation()?;
        self.nesting -= 1;
        let height = self.above([negated_height], token.span)?;
        Ok((Test::Not(Box::new(negated)), height))
    }

    /// `odd(…)`, `even(…)`, a test in parentheses, or a comparison.
    fn simple_test(&mut self) -> Result<Part<Test<N>>, ParseError> {
        let token = self.current();
        match token.kind {
            TokenKind::Keyword(keyword @ (Keyword::Odd | Keyword::Even)) => {
                self.advance();
                let (value, value_height) = self.argument()?;
                let height = self.above([value_height], token.span)?;
                let odd = Test::Odd(value);
                if keyword == Keyword::Odd {
                    Ok((odd, height))
                } else {
                    let height = self.above([height], token.span)?;
                    Ok((Test::Not(Box::new(odd)), height))
                }
            }
            TokenKind::OpenParenthesis if self.tests[self.position] => {
                self.advance();
                self.enter(token.span)?;
                let test = self.test()?;
                self.close(token.span)?;
                Ok(test)
            }
            TokenKind::Number
            | TokenKind::Minus
            | TokenKind::Name
            | TokenKind::OpenParenthesis
            | TokenKind::Keyword(Keyword::Halve | Keyword::Double) => self.comparison(),
            _ => Err(self.expected(Expected::Test)),
        }
    }

    /// Two expressions and the relation between them.
    fn comparison(&mut self) -> Result<Part<Test<N>>, ParseError> {
        let (left, left_height) = self.expression()?;
        let relation = self.current();
        let (relation_kind, swapped, negated) = match relation.kind {
            TokenKind::Equal => (Relation::Equal, false, false),
            TokenKind::NotEqual => (Relation::Equal, false, true),
            TokenKind::Less => (Relation::Less, false, false),
            TokenKind::LessOrEqual => (Relation::LessOrEqual, false, false),
            TokenKind::Greater => (Relation::Less, true, false),
            TokenKind::GreaterOrEqual => (Relation::LessOrEqual, true, false),
            _ => return Err(self.expected(Expected::Relation)),
        };
        self.advance();
        let (right, right_height) = self.expression()?;
        let height = self.above([left_height, right_height], relation.span)?;
        let (left, right) = if swapped { (right, left) } else { (left, right) };
        let comparison = Test::Compare(relation_kind, left, right);
        if negated {
            let height = self.above([height], relation.span)?;
            Ok((Test::Not(Box::new(comparison)), height))
        } else {
            Ok((comparison, height))
        }
    }

    /// Terms joined by `+` and `-`, grouped to the left.
    fn expression(&mut self) -> Result<Part<Expression<N>>, ParseError> {
        let (mut expression, mut height) = self.product()?;
        loop {
            let operator = match self.peek() {
                TokenKind::Plus => Operator::Add,
                TokenKind::Minus => Operator::Subtract,
                _ => return Ok((expression, height)),
            };
            let span = self.current().span;
            self.advance();
            let (right, right_height) = self.product()?;
            height = self.above([height, right_height], span)?;
            expression = Expression::Operation(operator, Box::new(expression), Box::new(right));
        }
    }

    /// Factors joined by `*`, `/` and `%`, grouped to the left.
    fn product(&mut self) -> Result<Part<Expression<N>>, ParseError> {
        let (mut expression, mut height) = self.factor()?;
        loop {
            let operator = match self.peek() {
                TokenKind::Times => Operator::Multiply,
                TokenKind::Divide => Operator::Quotient,
                TokenKind::Remainder => Operator::Remainder,
                _ => return Ok((expression, height)),
            };
            let span = self.current().span;
            self.advance();
            let (right, right_height) = self.factor()?;
            height = self.above([height, right_height], span)?;
            expression = Expression::Operation(operator, Box::new(expression), Box::new(right));
        }
    }

    /// A number, a variable, an element of an array, `halve(…)`,
    /// `double(…)`, or an expression in parentheses.
    fn factor(&mut self) -> Result<Part<Expression<N>>, ParseError> {
        let token = self.current();
        match token.kind {
            TokenKind::Number => {
                self.advance();
                let value = N::from_sign_and_magnitude(false, self.natural(token.span))
                    .expect("every arithmetic has the natural numbers");
                Ok((Expression::Constant(value), Height::LEAF))
            }
            TokenKind::Minus => {
                self.advance();
                let number = self.current();
                if number.kind != TokenKind::Number {
                    return Err(self.expected(Expected::Number));
                }
                self.advance();
                let span = Span::new(token.span.start, number.span.end);
                let value = N::from_sign_and_magnitude(true, self.natural(number.span))
                    .ok_or_else(|| ParseError::new(ParseErrorKind::NegativeNatural, span))?;
                Ok((Expression::Constant(value), Height::LEAF))
            }
            TokenKind::Name => {
                let variable = self.variable(token)?;
                self.advance();
                if self.peek() == TokenKind::OpenBracket {
                    self.used_as(token, variable, Kind::Array)?;
                    let (index, index_height) = self.index()?;
                    let height = self.above([index_height], token.span)?;
                    Ok((Expression::Element(variable, Box::new(index)), height))
                } else {
                    self.used_as(token, variable, Kind::Number)?;
                    Ok((Expression::Read(variable), Height::LEAF))
                }
            }
            TokenKind::Keyword(keyword @ (Keyword::Halve | Keyword::Double)) => {
                self.advance();
                let (operand, operand_height) = self.argument()?;
                let height = self.above([operand_height], token.span)?;
                let operator = if keyword == Keyword::Halve {
                    UnaryOperator::Halve
                } else {
                    UnaryOperator::Double
                };
                Ok((Expression::Unary(operator, Box::new(operand)), height))
            }
            TokenKind::OpenParenthesis => {
                self.advance();
                self.enter(token.span)?;
                let expression = self.expression()?;
                self.close(token.span)?;
                Ok(expression)
            }
            _ => Err(self.expected(Expected::Expression)),
        }
    }

    /// `(`, an expression, `)`: the argument of `odd`, `even`, `halve` or
    /// `double`.
    fn argument(&mut self) -> Result<Part<Expression<N>>, ParseError> {
        let open = self.current();
        if open.kind != TokenKind::OpenParenthesis {
            return Err(self.expected(Expected::OpenParenthesis));
        }
        self.advance();
        self.enter(open.span)?;
        let argument = self.expression()?;
        self.close(open.span)?;
        Ok(argument)
    }

    /// `[`, an expression, `]`: the index of an element.
    fn index(&mut self) -> Result<Part<Expression<N>>, ParseError> {
        let open = self.current();
        debug_assert_eq!(open.kind, TokenKind::OpenBracket, "an index starts with `[`");
        self.advance();
        self.enter(open.span)?;
        let index = self.expression()?;
        match self.peek() {
            TokenKind::CloseBracket => {
                self.advance();
                self.nesting -= 1;
                Ok(index)
            }
            TokenKind::End => Err(ParseError::new(ParseErrorKind::UnclosedBracket, open.span)),
            _ => Err(self.expected(Expected::CloseBracket)),
        }
    }

    /// The `)` of the `(` at `open`, and one level less.
    fn close(&mut self, open: Span) -> Result<(), ParseError> {
        match self.peek() {
            TokenKind::CloseParenthesis => {
                self.advance();
                self.nesting -= 1;
                Ok(())
            }
            TokenKind::End => Err(ParseError::new(ParseErrorKind::UnclosedParenthesis, open)),
            _ => Err(self.expected(Expected::CloseParenthesis)),
        }
    }

    /// One level deeper, at the bracket, `not` or `else if` at `span`.
    fn enter(&mut self, span: Span) -> Result<(), ParseError> {
        self.nesting += 1;
        if self.nesting > MAXIMUM_NESTING {
            let kind = ParseErrorKind::TooDeep { maximum: MAXIMUM_NESTING };
            return Err(ParseError::new(kind, span));
        }
        Ok(())
    }

    /// The height of a node above parts of these heights, or the error at
    /// `span`, the node's own token, if that is too deep for a program.
    fn above(
        &self,
        children: impl IntoIterator<Item = Height>,
        span: Span,
    ) -> Result<Height, ParseError> {
        let deepest = children.into_iter().map(|height| height.0).max().unwrap_or(0);
        let height = deepest + 1;
        if height > MAXIMUM_NESTING {
            let kind = ParseErrorKind::TooDeep { maximum: MAXIMUM_NESTING };
            return Err(ParseError::new(kind, span));
        }
        Ok(Height(height))
    }

    /// The variable a name token names.
    fn variable(&self, token: Token) -> Result<Variable, ParseError> {
        let name = self.text(token.span);
        self.names.iter().position(|known| known == name).map(Variable::new).ok_or_else(|| {
            ParseError::new(ParseErrorKind::UnknownVariable(name.to_owned()), token.span)
        })
    }

    /// Checks that the variable a name token names holds what it is used
    /// as.
    fn used_as(&self, token: Token, variable: Variable, used_as: Kind) -> Result<(), ParseError> {
        let holds = self.kinds[variable.position()];
        if holds == used_as {
            Ok(())
        } else {
            let name = self.text(token.span).to_owned();
            Err(ParseError::new(ParseErrorKind::WrongKind { name, holds, used_as }, token.span))
        }
    }

    /// The number a number token spells.
    fn natural(&self, span: Span) -> Natural {
        self.text(span).parse().expect("the lexer reads digits only as a number")
    }

    fn text(&self, span: Span) -> &str {
        span.text(self.source)
    }

    fn current(&self) -> Token {
        self.tokens[self.position]
    }

    fn peek(&self) -> TokenKind {
        self.current().kind
    }

    fn advance(&mut self) {
        if self.position + 1 < self.tokens.len() {
            self.position += 1;
        }
    }

    /// That `expected` was expected where the current token is.
    fn expected(&self, expected: Expected) -> ParseError {
        ParseError::new(ParseErrorKind::Expected(expected), self.current().span)
    }
}
