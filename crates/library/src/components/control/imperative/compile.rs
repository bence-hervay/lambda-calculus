//! A program as a term: a statement on the store, built of the components
//! of `state`, `escape` and this group.

use lambda_term::option::named_option;
use lambda_term::{Index, TermId, TermStore};

use super::Imperatives;
use super::arithmetic::{Arithmetic, Operations};
use super::syntax::{Command, Expression, Program, Test};
use super::value::Slot;
use crate::components::control::escape::Escapes;
use crate::components::control::state::Statements;
use crate::components::control::state::store::{Store, StoreLayout, Variable};
use crate::components::{Booleans, ComponentGroup};
use crate::library::{Library, LoadError};
use crate::number::Natural;
use crate::typed::control::Statement;
use crate::typed::{Boolean, Typed};

/// How an assignment treats the value it stores.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Assignment {
    /// The value is evaluated in full, with the force of the
    /// [arithmetic](Arithmetic), before the store is replaced: a loop keeps
    /// no more memory however long it runs, at the price of the force,
    /// which walks every bit of the value. A write to an element of an
    /// array builds the new trie down to the element and evaluates the new
    /// length as well.
    #[default]
    Strict,
    /// The value is stored unevaluated, and computed as far as whoever
    /// reads it looks: cheaper in beta-steps, but a value that is only read
    /// at the end keeps every assignment to it alive until then. A write to
    /// an element of an array leaves the new trie below its root and the
    /// new length unevaluated as well.
    Lazy,
}

named_option! {
    Assignment: "assignment" {
        Strict => "strict",
        Lazy => "lazy",
    }
}

/// How a program is compiled.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct CompileOptions {
    /// How assignments treat their values.
    pub assignment: Assignment,
}

impl CompileOptions {
    /// Strict assignment.
    pub const DEFAULT: Self = Self { assignment: Assignment::Strict };
}

/// A program as a term: a statement on the stores of its layout, whose
/// variables hold numbers of type `N` or arrays of them.
pub type Compiled<N, L> = Typed<Statement<Store<Slot<N>, L>>>;

/// The program as a statement on its stores, with
/// [the default options](CompileOptions::DEFAULT).
///
/// # Errors
///
/// Fails if `library` lacks one of the components the program is built
/// of; a library that has loaded every definition of the standard library
/// has them all.
pub fn compile<N: Arithmetic, L: StoreLayout>(
    program: &Program<N, L>,
    library: &mut Library,
) -> Result<Compiled<N, L>, LoadError> {
    compile_with(program, library, CompileOptions::DEFAULT)
}

/// The program as a statement on its stores.
///
/// A command that leaves no block around it is built of the components
/// of [`state`](crate::components::control::state); one that does is built
/// of those of [`escape`](crate::components::control::escape), with every
/// part that leaves nothing built as before and made escapable as a
/// whole, so that a program pays for leaving only where it can leave.
///
/// # Errors
///
/// Fails if `library` lacks one of the components the program is built
/// of; a library that has loaded every definition of the standard library
/// has them all.
pub fn compile_with<N: Arithmetic, L: StoreLayout>(
    program: &Program<N, L>,
    library: &mut Library,
    options: CompileOptions,
) -> Result<Compiled<N, L>, LoadError> {
    let parts = Parts::<N>::bind(library)?;
    let store = library.store_mut();
    let zero = N::encode(&N::Value::from(Natural::zero()), store).term();
    let mut compiler = Compiler { parts, layout: program.layout(), options, zero, store };
    let term = compiler.direct(program.body());
    Ok(Typed::assume(term))
}

/// The terms a program is built of.
struct Parts<N: Arithmetic> {
    statements: Statements,
    escapes: Escapes,
    imperatives: Imperatives,
    booleans: Booleans,
    operations: Operations<N>,
}

impl<N: Arithmetic> Parts<N> {
    /// The parts in `library`.
    fn bind(library: &mut Library) -> Result<Self, LoadError> {
        Ok(Self {
            statements: Statements::bind(library)?,
            escapes: Escapes::bind(library)?,
            imperatives: Imperatives::bind(library)?,
            booleans: Booleans::bind(library)?,
            operations: N::operations(library)?,
        })
    }
}

/// A compilation in progress.
struct Compiler<'program, 'store, N: Arithmetic, L: StoreLayout> {
    parts: Parts<N>,
    layout: &'program L,
    options: CompileOptions,
    /// The number zero, which an array has outside its indices.
    zero: TermId,
    store: &'store mut TermStore,
}

/// The type the terms of a compiled program stand for: the components are
/// instantiated at it, though only their terms are used.
type State = Boolean;

impl<N: Arithmetic, L: StoreLayout> Compiler<'_, '_, N, L> {
    /// `λstore. value` for an expression, a function from the store to the
    /// value.
    fn expression(&mut self, expression: &Expression<N>) -> TermId {
        match expression {
            Expression::Constant(value) => {
                let value = N::encode(value, self.store).term();
                self.store.abs(value)
            }
            Expression::Read(variable) => self.getter(*variable),
            Expression::Element(array, index) => {
                // imperative_element key zero get index
                let element = self.parts.imperatives.element::<State, State, State>().term().term();
                let key = self.parts.operations.key.term().term();
                let get = self.getter(*array);
                let index = self.expression(index);
                self.store.app_many(element, [key, self.zero, get, index])
            }
            Expression::Operation(operator, left, right) => {
                let operation = self.parts.operations.operation(*operator).term().term();
                self.apply2(operation, left, right)
            }
            Expression::Unary(operator, operand) => {
                let operation = self.parts.operations.unary(*operator).term().term();
                self.apply(operation, operand)
            }
        }
    }

    /// The getter of a variable of the program.
    fn getter(&mut self, variable: Variable) -> TermId {
        self.layout.getter(variable, self.store).expect("a program reads its own variables")
    }

    /// The setter of a variable of the program.
    fn setter(&mut self, variable: Variable) -> TermId {
        self.layout.setter(variable, self.store).expect("a program assigns its own variables")
    }

    /// `imperative_apply operation operand`.
    fn apply(&mut self, operation: TermId, operand: &Expression<N>) -> TermId {
        let apply = self.parts.imperatives.apply::<State, State, State>().term().term();
        let operand = self.expression(operand);
        self.store.app_many(apply, [operation, operand])
    }

    /// `imperative_apply2 operation left right`.
    fn apply2(&mut self, operation: TermId, left: &Expression<N>, right: &Expression<N>) -> TermId {
        let apply2 = self.parts.imperatives.apply2::<State, State, State, State>().term().term();
        let left = self.expression(left);
        let right = self.expression(right);
        self.store.app_many(apply2, [operation, left, right])
    }

    /// A test as a function from the store to a truth value.
    fn test(&mut self, test: &Test<N>) -> TermId {
        match test {
            Test::Compare(relation, left, right) => {
                let decision = self.parts.operations.relation(*relation).term().term();
                self.apply2(decision, left, right)
            }
            Test::Odd(value) => {
                let is_odd = self.parts.operations.is_odd.term().term();
                self.apply(is_odd, value)
            }
            Test::Not(test) => {
                let apply = self.parts.imperatives.apply::<State, State, State>().term().term();
                let not = self.parts.booleans.not().term().term();
                let test = self.test(test);
                self.store.app_many(apply, [not, test])
            }
            Test::And(first, second) | Test::Or(first, second) => {
                let apply2 =
                    self.parts.imperatives.apply2::<State, State, State, State>().term().term();
                let connective = if matches!(test, Test::And(..)) {
                    self.parts.booleans.and().term().term()
                } else {
                    self.parts.booleans.or().term().term()
                };
                let first = self.test(first);
                let second = self.test(second);
                self.store.app_many(apply2, [connective, first, second])
            }
        }
    }

    /// A command that leaves no block around it, as a statement.
    fn direct(&mut self, command: &Command<N>) -> TermId {
        let statements = self.parts.statements;
        match command {
            Command::Skip => statements.skip::<State>().term().term(),
            Command::Assign(variable, expression) => {
                let setter = self.setter(*variable);
                let expression = self.expression(expression);
                match self.options.assignment {
                    Assignment::Lazy => {
                        let assign = self.parts.imperatives.assign::<State, State>().term().term();
                        self.store.app_many(assign, [setter, expression])
                    }
                    Assignment::Strict => {
                        let assign =
                            self.parts.imperatives.assign_strict::<State, State>().term().term();
                        let force = self.parts.operations.force.term().term();
                        self.store.app_many(assign, [force, setter, expression])
                    }
                }
            }
            Command::AssignElement(array, index, expression) => {
                let key = self.parts.operations.key.term().term();
                let get = self.getter(*array);
                let set = self.setter(*array);
                let index = self.expression(index);
                let expression = self.expression(expression);
                let imperatives = self.parts.imperatives;
                match self.options.assignment {
                    Assignment::Lazy => {
                        let write = imperatives.write::<State, State, State>().term().term();
                        self.store.app_many(write, [key, get, set, index, expression])
                    }
                    Assignment::Strict => {
                        let write = imperatives.write_strict::<State, State, State>().term().term();
                        let force = self.parts.operations.force.term().term();
                        self.store.app_many(write, [force, key, get, set, index, expression])
                    }
                }
            }
            Command::Sequence(commands) => {
                let sequence = statements.sequence::<State>().term().term();
                let parts: Vec<TermId> =
                    commands.iter().map(|command| self.direct(command)).collect();
                self.nest(sequence, parts, statements.skip::<State>().term().term())
            }
            Command::If(test, then, otherwise) => {
                let choice = statements.if_else::<State>().term().term();
                let test = self.test(test);
                let then = self.direct(then);
                let otherwise = self.direct(otherwise);
                self.store.app_many(choice, [test, then, otherwise])
            }
            Command::While(test, body) => {
                let repeat = statements.while_loop::<State>().term().term();
                let test = self.test(test);
                let body = self.direct(body);
                self.store.app_many(repeat, [test, body])
            }
            Command::Block(body) => {
                if body.reach() == 0 {
                    self.direct(body)
                } else {
                    // escape_run (escape_block (λleave. body))
                    let run = self.parts.escapes.run::<State>().term().term();
                    let block = self.block(body);
                    self.store.app(run, block)
                }
            }
            Command::Leave(_) => unreachable!("a leave leaves a block around it"),
        }
    }

    /// `escape_block (λleave. body)`.
    fn block(&mut self, body: &Command<N>) -> TermId {
        let block = self.parts.escapes.block::<State>().term().term();
        let body = self.escaping(body);
        let body = self.store.abs(body);
        self.store.app(block, body)
    }

    /// A command as an escapable statement, inside as many blocks as the
    /// leaves in it name: the blocks are its free variables, the innermost
    /// at index zero.
    fn escaping(&mut self, command: &Command<N>) -> TermId {
        let escapes = self.parts.escapes;
        if command.reach() == 0 {
            let statement = self.direct(command);
            return self.lift(statement);
        }
        match command {
            Command::Sequence(commands) => {
                // The parts that leave nothing, run together, are made
                // escapable as a whole.
                let mut parts = Vec::new();
                let mut run: Vec<&Command<N>> = Vec::new();
                for command in commands {
                    if command.reach() == 0 {
                        run.push(command);
                    } else {
                        self.flush(&mut run, &mut parts);
                        parts.push(self.escaping(command));
                    }
                }
                self.flush(&mut run, &mut parts);
                let sequence = escapes.sequence::<State>().term().term();
                let skip = escapes.skip::<State>().term().term();
                self.nest(sequence, parts, skip)
            }
            Command::If(test, then, otherwise) => {
                let choice = escapes.if_else::<State>().term().term();
                let test = self.test(test);
                let then = self.escaping(then);
                let otherwise = self.escaping(otherwise);
                self.store.app_many(choice, [test, then, otherwise])
            }
            Command::While(test, body) => {
                let repeat = escapes.while_loop::<State>().term().term();
                let test = self.test(test);
                let body = self.escaping(body);
                self.store.app_many(repeat, [test, body])
            }
            Command::Block(body) => self.block(body),
            Command::Leave(block) => self.store.var(Index::new(block.get())),
            Command::Skip | Command::Assign(..) | Command::AssignElement(..) => {
                unreachable!("leaves no block")
            }
        }
    }

    /// Adds the commands of `run`, if any, to `parts` as one escapable
    /// statement, and empties `run`.
    fn flush(&mut self, run: &mut Vec<&Command<N>>, parts: &mut Vec<TermId>) {
        if run.is_empty() {
            return;
        }
        let sequence = self.parts.statements.sequence::<State>().term().term();
        let skip = self.parts.statements.skip::<State>().term().term();
        let statements: Vec<TermId> = run.drain(..).map(|command| self.direct(command)).collect();
        let statement = self.nest(sequence, statements, skip);
        parts.push(self.lift(statement));
    }

    /// `escape_statement statement`.
    fn lift(&mut self, statement: TermId) -> TermId {
        let lift = self.parts.escapes.statement::<State>().term().term();
        self.store.app(lift, statement)
    }

    /// `sequence a (sequence b (… z))`, the statement itself if there is
    /// one, and `skip` if there is none.
    fn nest(&mut self, sequence: TermId, statements: Vec<TermId>, skip: TermId) -> TermId {
        let mut statements = statements.into_iter().rev();
        let Some(last) = statements.next() else { return skip };
        statements.fold(last, |rest, statement| self.store.app_many(sequence, [statement, rest]))
    }
}
