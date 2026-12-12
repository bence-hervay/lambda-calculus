//! Six programs to run, each over numbers of any [`Arithmetic`] and over
//! a store of the [default layout](TupleTree::new) for its variables; the
//! sieve keeps an array besides.
//!
//! Each says which variables hold its input and its result; the others
//! start with any value, which the program sets before it reads. Beside
//! Collatz stands the form of it that lost, by division.
//!
//! Each is also written out in the [text form](super::text), as
//! [`print`](fn@super::text::print) writes it, in a file of its own name
//! beside this module (`programs/factorial.imp`, …); the tests read every
//! file and check that it is the program built here.

use super::arithmetic::Arithmetic;
use super::syntax::{BlockIndex, Command, Expression, Program, Test};
use crate::components::control::state::store::{TupleTree, Variable};
use crate::number::Natural;

/// The number `value`.
fn number<N: Arithmetic>(value: u64) -> Expression<N> {
    Expression::natural(Natural::from(value))
}

/// The value of the variable at `position`.
fn read<N: Arithmetic>(position: usize) -> Expression<N> {
    Expression::read(Variable::new(position))
}

/// `variable := expression`, for the variable at `position`.
fn assign<N: Arithmetic>(position: usize, expression: Expression<N>) -> Command<N> {
    Command::assign(Variable::new(position), expression)
}

/// The program over a store of `variables` variables.
fn program<N: Arithmetic>(variables: usize, body: Command<N>) -> Program<N, TupleTree> {
    Program::new(TupleTree::new(variables), body).expect("the programs of this module are programs")
}

/// `n!` for `n` in variable 0, into variable 1:
///
/// ```text
/// r := 1; while n ≠ 0 { r := r · n; n := n − 1 }
/// ```
#[must_use]
pub fn factorial<N: Arithmetic>() -> Program<N, TupleTree> {
    let (n, r) = (0, 1);
    program(
        2,
        Command::sequence([
            assign(r, number(1)),
            Command::while_loop(
                Test::not_equal(read(n), number(0)),
                Command::sequence([assign(r, read(r) * read(n)), assign(n, read(n) - number(1))]),
            ),
        ]),
    )
}

/// The greatest common divisor of variables 0 and 1, by Euclid's
/// algorithm with remainders, into variable 0:
///
/// ```text
/// while b ≠ 0 { t := a % b; a := b; b := t }
/// ```
#[must_use]
pub fn greatest_common_divisor<N: Arithmetic>() -> Program<N, TupleTree> {
    let (a, b, t) = (0, 1, 2);
    program(
        3,
        Command::while_loop(
            Test::not_equal(read(b), number(0)),
            Command::sequence([
                assign(t, read(a) % read(b)),
                assign(a, read(b)),
                assign(b, read(t)),
            ]),
        ),
    )
}

/// The number of steps the Collatz sequence from variable 0 takes to
/// reach 1, into variable 1:
///
/// ```text
/// s := 0;
/// while 1 < n { if odd n { n := 3 · n + 1 } else { n := halve n }; s := s + 1 }
/// ```
#[must_use]
pub fn collatz_steps<N: Arithmetic>() -> Program<N, TupleTree> {
    let (n, s) = (0, 1);
    program(
        2,
        Command::sequence([
            assign(s, number(0)),
            Command::while_loop(
                Test::less(number(1), read(n)),
                Command::sequence([
                    Command::if_else(
                        Test::odd(read(n)),
                        assign(n, number(3) * read(n) + number(1)),
                        assign(n, read(n).halve()),
                    ),
                    assign(s, read(s) + number(1)),
                ]),
            ),
        ]),
    )
}

/// The same as [`collatz_steps`] with a remainder and a quotient where it
/// asks for parity and halves: the loser. It takes several times the
/// beta-steps, as the [tables of the family](super::super#what-programs-cost)
/// show, because dividing by two walks the numeral as any division does,
/// where halving drops its last bit.
///
/// ```text
/// s := 0;
/// while 1 < n { if n % 2 = 0 { n := n / 2 } else { n := 3 · n + 1 }; s := s + 1 }
/// ```
#[must_use]
pub fn collatz_steps_by_division<N: Arithmetic>() -> Program<N, TupleTree> {
    let (n, s) = (0, 1);
    program(
        2,
        Command::sequence([
            assign(s, number(0)),
            Command::while_loop(
                Test::less(number(1), read(n)),
                Command::sequence([
                    Command::if_else(
                        Test::equal(read(n) % number(2), number(0)),
                        assign(n, read(n) / number(2)),
                        assign(n, number(3) * read(n) + number(1)),
                    ),
                    assign(s, read(s) + number(1)),
                ]),
            ),
        ]),
    )
}

/// `1² + 2² + … + n²` for `n` in variable 0, into variable 2:
///
/// ```text
/// s := 0; i := 1; while i ≤ n { s := s + i · i; i := i + 1 }
/// ```
#[must_use]
pub fn sum_of_squares<N: Arithmetic>() -> Program<N, TupleTree> {
    let (n, i, s) = (0, 1, 2);
    program(
        3,
        Command::sequence([
            assign(s, number(0)),
            assign(i, number(1)),
            Command::while_loop(
                Test::less_or_equal(read(i), read(n)),
                Command::sequence([
                    assign(s, read(s) + read(i) * read(i)),
                    assign(i, read(i) + number(1)),
                ]),
            ),
        ]),
    )
}

/// The number of primes below variable 0, into variable 1, by trial
/// division; a divisor found leaves the block that would count the
/// candidate:
///
/// ```text
/// c := 0; p := 2;
/// while p < n {
///     block {
///         d := 2;
///         while d · d ≤ p { if p % d = 0 { leave }; d := d + 1 }
///         c := c + 1
///     }
///     p := p + 1
/// }
/// ```
#[must_use]
pub fn primes_below<N: Arithmetic>() -> Program<N, TupleTree> {
    let (n, c, p, d) = (0, 1, 2, 3);
    let trial = Command::sequence([
        assign(d, number(2)),
        Command::while_loop(
            Test::less_or_equal(read(d) * read(d), read(p)),
            Command::sequence([
                Command::when(
                    Test::equal(read(p) % read(d), number(0)),
                    Command::leave(BlockIndex::INNERMOST),
                ),
                assign(d, read(d) + number(1)),
            ]),
        ),
        assign(c, read(c) + number(1)),
    ]);
    program(
        4,
        Command::sequence([
            assign(c, number(0)),
            assign(p, number(2)),
            Command::while_loop(
                Test::less(read(p), read(n)),
                Command::sequence([Command::block(trial), assign(p, read(p) + number(1))]),
            ),
        ]),
    )
}

/// The number of primes below variable 0, into variable 1, by the sieve of
/// Eratosthenes: each prime marks its multiples, from its square on, in
/// the array of variable 4, which starts with no elements:
///
/// ```text
/// c := 0; p := 2;
/// while p < n {
///     if composite[p] = 0 {
///         c := c + 1; m := p · p;
///         while m < n { composite[m] := 1; m := m + p }
///     }
///     p := p + 1
/// }
/// ```
#[must_use]
pub fn sieve<N: Arithmetic>() -> Program<N, TupleTree> {
    let (n, c, p, m) = (0, 1, 2, 3);
    let composite = Variable::new(4);
    let mark = Command::while_loop(
        Test::less(read(m), read(n)),
        Command::sequence([
            Command::assign_element(composite, read(m), number(1)),
            assign(m, read(m) + read(p)),
        ]),
    );
    let prime =
        Command::sequence([assign(c, read(c) + number(1)), assign(m, read(p) * read(p)), mark]);
    let body = Command::sequence([
        assign(c, number(0)),
        assign(p, number(2)),
        Command::while_loop(
            Test::less(read(p), read(n)),
            Command::sequence([
                Command::when(
                    Test::equal(Expression::element(composite, read(p)), number(0)),
                    prime,
                ),
                assign(p, read(p) + number(1)),
            ]),
        ),
    ]);
    Program::with_arrays(TupleTree::new(5), [composite], body)
        .expect("the programs of this module are programs")
}
