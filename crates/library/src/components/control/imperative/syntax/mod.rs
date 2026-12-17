//! The syntax of a program: commands over a store of variables, and the
//! expressions and tests inside them.
//!
//! The tree is plain data, built with the functions of each type or the
//! operators of Rust (`+`, `-`, `*`, `/`, `%` on expressions, `!` on
//! tests).
//! A [`Program`] checks it once against its store, and keeps it as it is.
//!
//! The walks over a program (compiling it, running it natively) recurse on
//! how deeply its commands, tests and expressions nest, as the `Drop` of
//! the boxed tree does anyway, and never on how long it runs. A program is
//! refused if it nests deeper than [`MAXIMUM_NESTING`], which its check
//! measures with a stack of its own, so the walks recurse at most that
//! deep.

mod command;
mod expression;
mod operator;
mod program;
mod test;

pub use self::command::{BlockIndex, Command};
pub use self::expression::Expression;
pub use self::operator::{Operator, Relation, UnaryOperator};
pub use self::program::{MAXIMUM_NESTING, Program, ProgramError};
pub use self::test::Test;
