//! The statements the components of the group are checked with.
//!
//! The samples of an escapable statement are `escape_skip` and statements
//! that leave with a constant state, which show little of an order; the
//! checks hand the components statements made from the successor and
//! doubling, whose results tell which ran and in what order, and bodies of
//! blocks that leave in the middle.

use lambda_term::Index;

use super::{Escapes, Native, sequenced};
use crate::components::control::iteration::checks::{BinaryCondition, finite_loops};
use crate::components::control::state::{Statements, as_statement};
use crate::components::{BinaryNumerals, ComponentGroup};
use crate::library::{Library, LoadError};
use crate::reference::Specified;
use crate::reference::native::unary;
use crate::typed::control::{Escapable, Statement};
use crate::typed::number::Binary;
use crate::typed::{Function, Typed};

/// The arguments a check supplies, one tuple for each application, or why
/// the library could not supply them.
type Supply<Arguments> = Result<Vec<Arguments>, LoadError>;

/// An escapable statement on binary numerals.
type BinaryEscapable = Specified<Escapable<Binary>>;

/// A body of a block on binary numerals.
type BinaryBody = Specified<Function<Escapable<Binary>, Escapable<Binary>>>;

/// The successor and doubling, as statements.
fn changes(library: &Library) -> Result<[Specified<Statement<Binary>>; 2], LoadError> {
    let numerals = BinaryNumerals::bind(library)?;
    Ok([as_statement(&numerals.successor()), as_statement(&numerals.double())])
}

/// Going on, leaving, the successor and doubling.
fn basic(library: &mut Library) -> Result<Vec<BinaryEscapable>, LoadError> {
    let escapes = Escapes::bind(library)?;
    let [successor, double] = changes(library)?;
    let store = library.store_mut();
    let statement = escapes.statement::<Binary>();
    Ok(vec![
        escapes.skip(),
        escapes.exit(),
        statement.apply(&successor, store),
        statement.apply(&double, store),
    ])
}

/// The statements that are not escapable.
pub(super) fn statements(library: &mut Library) -> Supply<(Specified<Statement<Binary>>,)> {
    Statements::bind(library)?;
    Ok(changes(library)?.into_iter().map(|change| (change,)).collect())
}

/// Every ordered pair of the basic escapable statements.
pub(super) fn escapable_pairs(library: &mut Library) -> Supply<(BinaryEscapable, BinaryEscapable)> {
    let basic = basic(library)?;
    Ok(basic
        .iter()
        .flat_map(|first| basic.iter().map(move |second| (first.clone(), second.clone())))
        .collect())
}

/// The basic escapable statements, and doubling followed by leaving and
/// the successor, which never runs.
pub(super) fn escapables(library: &mut Library) -> Supply<(BinaryEscapable,)> {
    let escapes = Escapes::bind(library)?;
    let mut escapables = basic(library)?;
    let store = library.store_mut();
    let skipped = escapes.sequence().apply(&escapables[1], store).apply(&escapables[2], store);
    let doubled_then_left = escapes.sequence().apply(&escapables[3], store).apply(&skipped, store);
    escapables.push(doubled_then_left);
    Ok(escapables.into_iter().map(|escapable| (escapable,)).collect())
}

/// Bodies of blocks: one that leaves at once, one that never leaves, and
/// one that doubles, leaves, and would then add one.
pub(super) fn bodies(library: &mut Library) -> Supply<(BinaryBody,)> {
    let escapes = Escapes::bind(library)?;
    let [successor, double] = changes(library)?;
    let store = library.store_mut();
    let statement = escapes.statement::<Binary>();
    let add_one = statement.apply(&successor, store);
    let twice = statement.apply(&double, store);
    let (Ok(add_one_meaning), Ok(twice_meaning)) =
        (add_one.reference().cloned(), twice.reference().cloned())
    else {
        unreachable!("the meaning of a component applied to a component is a closure")
    };
    let sequence = escapes.sequence::<Binary>().term().term();
    // λleave. leave
    let leave = store.var(Index::ZERO);
    let at_once = store.abs(leave);
    // λleave. escape_statement binary_successor
    let never = store.abs(add_one.term().term());
    // λleave. escape_sequence twice (escape_sequence leave add_one)
    let rest = store.app_many(sequence, [leave, add_one.term().term()]);
    let midway = store.app_many(sequence, [twice.term().term(), rest]);
    let midway = store.abs(midway);
    let never_meaning = {
        let add_one = add_one_meaning.clone();
        unary(move |_: Native<Binary>| add_one.clone())
    };
    let midway_meaning = unary(move |leave: Native<Binary>| {
        let rest = sequenced::<Binary>(leave, add_one_meaning.clone());
        sequenced::<Binary>(twice_meaning.clone(), rest)
    });
    Ok(vec![
        (Specified::new(Typed::assume(at_once), unary(|leave: Native<Binary>| leave)),),
        (Specified::new(Typed::assume(never), never_meaning),),
        (Specified::new(Typed::assume(midway), midway_meaning),),
    ])
}

/// Every condition with every ordered pair of different basic statements.
pub(super) fn choices(
    library: &mut Library,
) -> Supply<(BinaryCondition, BinaryEscapable, BinaryEscapable)> {
    let numerals = BinaryNumerals::bind(library)?;
    let conditions = [numerals.is_odd(), numerals.is_zero()];
    let pairs = escapable_pairs(library)?;
    Ok(conditions
        .iter()
        .flat_map(|condition| {
            pairs
                .iter()
                .filter(|(then, otherwise)| then.term() != otherwise.term())
                .map(move |(then, otherwise)| (condition.clone(), then.clone(), otherwise.clone()))
        })
        .collect())
}

/// Loops that end: the conditions and steps of the loops' own checks, the
/// steps made escapable, and the first condition with a body that leaves
/// once the state is odd.
pub(super) fn loops(library: &mut Library) -> Supply<(BinaryCondition, BinaryEscapable)> {
    let escapes = Escapes::bind(library)?;
    let numerals = BinaryNumerals::bind(library)?;
    let finite = finite_loops(library)?;
    let store = library.store_mut();
    let statement = escapes.statement::<Binary>();
    let mut loops: Vec<(BinaryCondition, BinaryEscapable)> = finite
        .iter()
        .map(|(condition, step)| (condition.clone(), statement.apply(&as_statement(step), store)))
        .collect();
    // While not zero: count down, but leave the whole program once the
    // state is odd.
    let count_down = statement.apply(&as_statement(&numerals.predecessor()), store);
    let leave_if_odd = escapes
        .if_else()
        .apply(&numerals.is_odd(), store)
        .apply(&escapes.exit(), store)
        .apply(&escapes.skip(), store);
    let body = escapes.sequence().apply(&count_down, store).apply(&leave_if_odd, store);
    loops.push((finite[0].0.clone(), body));
    Ok(loops)
}
