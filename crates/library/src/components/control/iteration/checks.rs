//! The arguments the loops are checked with: conditions that fail, bodies
//! that tell the order of their rounds, and real forces.
//!
//! The samples of a function type are constant functions, and a loop whose
//! condition is constantly true runs for ever, its reference included. So
//! every loop is checked after it is handed conditions and bodies from the
//! library, at states that are binary numerals, and on the samples of
//! whatever arguments remain.

use lambda_term::{Index, TermId, TermStore};

use super::Condition;
use super::IndexedStep;
use super::Step;
use crate::components::control::force::Forces;
use crate::components::{BinaryNumerals, Booleans, ComponentGroup};
use crate::encoding::Encoding;
use crate::library::{Library, LoadError};
use crate::number::Natural;
use crate::reference::native::{binary, unary};
use crate::reference::{Sampled, Specified, projections};
use crate::typed::control::Force;
use crate::typed::number::Binary;
use crate::typed::{Church, Function, List, TermType, Typed};

/// The arguments a check supplies, one tuple for each application, or why
/// the library could not supply them.
pub(in crate::components::control) type Supply<Arguments> = Result<Vec<Arguments>, LoadError>;

/// A force for the states of the checks.
type BinaryForce = Specified<Force<Binary>>;

/// A condition that fails on every sample after a few steps.
pub(in crate::components::control) type BinaryCondition = Specified<Condition<Binary>>;

/// A step of a loop on binary numerals.
pub(in crate::components::control) type BinaryStep = Specified<Step<Binary>>;

/// A condition and a step that end every loop on every sample.
pub(in crate::components::control) type FiniteLoop = (BinaryCondition, BinaryStep);

/// A body that is handed a number besides the state.
type BinaryIndexedStep = Specified<IndexedStep<Binary, Binary>>;

/// The forces a strict loop on binary numerals is checked with: the one
/// that walks every bit, and the one that does nothing.
fn forces(library: &Library) -> Result<[BinaryForce; 2], LoadError> {
    let forces = Forces::bind(library)?;
    Ok([forces.binary(), forces.nothing()])
}

/// `λx. outer (inner x)` for two closed functions, with the composition of
/// their meanings.
fn compose<A, B, C>(
    outer: &Specified<Function<B, C>>,
    inner: &Specified<Function<A, B>>,
    store: &mut TermStore,
) -> Specified<Function<A, C>>
where
    A: TermType,
    B: TermType,
    C: TermType,
{
    let argument = store.var(Index::ZERO);
    let applied = store.app(inner.term().term(), argument);
    let applied = store.app(outer.term().term(), applied);
    let term = Typed::assume(store.abs(applied));
    let reference = match (outer.reference(), inner.reference()) {
        (Ok(outer), Ok(inner)) => {
            let (outer, inner) = (outer.clone(), inner.clone());
            Ok(unary(move |value| outer(inner(value)?)))
        }
        (Err(overflow), _) | (_, Err(overflow)) => Err(overflow),
    };
    Specified::from_parts(term, reference)
}

/// `λn. less n bound`: whether a number is below `bound`.
fn below(less: TermId, bound: u64, store: &mut TermStore) -> BinaryCondition {
    let limit = Binary::encode(&Natural::from(bound), store).term();
    let number = store.var(Index::ZERO);
    let applied = store.app(less, number);
    let applied = store.app(applied, limit);
    let bound = Natural::from(bound);
    Specified::new(Typed::assume(store.abs(applied)), unary(move |number: Natural| number < bound))
}

/// `λn. false`: the condition that fails at once.
fn never(falsity: TermId, store: &mut TermStore) -> BinaryCondition {
    Specified::new(Typed::assume(store.abs(falsity)), unary(|_: Natural| false))
}

/// Conditions with steps that end every loop on every sample: counting
/// down to zero, counting up to ten, halving while odd, and no round at
/// all.
pub(in crate::components::control) fn finite_loops(library: &mut Library) -> Supply<FiniteLoop> {
    let numerals = BinaryNumerals::bind(library)?;
    let booleans = Booleans::bind(library)?;
    let store = library.store_mut();
    let not_zero = compose(&booleans.not(), &numerals.is_zero(), store);
    let below_ten = below(numerals.less().term().term(), 10, store);
    let never = never(booleans.falsity().term().term(), store);
    Ok(vec![
        (not_zero, numerals.predecessor()),
        (below_ten, numerals.successor()),
        (numerals.is_odd(), numerals.halve()),
        (never, numerals.successor()),
    ])
}

/// What `loop_while` and `loop_while_fuel` are checked with.
pub(super) fn conditions_and_steps(library: &mut Library) -> Supply<FiniteLoop> {
    finite_loops(library)
}

/// What `loop_while_strict` is checked with.
pub(super) fn forces_conditions_and_steps(
    library: &mut Library,
) -> Supply<(BinaryForce, BinaryCondition, BinaryStep)> {
    let forces = forces(library)?;
    let loops = finite_loops(library)?;
    Ok(forces
        .iter()
        .flat_map(|force| {
            loops.iter().map(|(condition, step)| (force.clone(), condition.clone(), step.clone()))
        })
        .collect())
}

/// What `loop_bounded` is checked with: bounds below, at and beyond the
/// number of rounds the condition allows.
pub(super) fn bounds_conditions_and_steps(
    library: &mut Library,
) -> Supply<(Specified<Church>, BinaryCondition, BinaryStep)> {
    let loops = finite_loops(library)?;
    let store = library.store_mut();
    let bounds: Vec<Specified<Church>> =
        [0, 1, 3, 12].into_iter().map(|bound| Specified::value(bound, store)).collect();
    Ok(bounds
        .iter()
        .flat_map(|bound| {
            loops.iter().map(|(condition, step)| (bound.clone(), condition.clone(), step.clone()))
        })
        .collect())
}

/// Steps that are not constant: the successor, doubling, and halving.
fn steps(library: &Library) -> Supply<BinaryStep> {
    let numerals = BinaryNumerals::bind(library)?;
    Ok(vec![numerals.successor(), numerals.double_plus_one(), numerals.halve()])
}

/// What `loop_repeat` is checked with.
pub(super) fn counts_and_steps(library: &mut Library) -> Supply<(Specified<Church>, BinaryStep)> {
    let steps = steps(library)?;
    let store = library.store_mut();
    let counts: Vec<Specified<Church>> =
        [0, 1, 2, 5].into_iter().map(|count| Specified::value(count, store)).collect();
    Ok(counts
        .iter()
        .flat_map(|count| steps.iter().map(|step| (count.clone(), step.clone())))
        .collect())
}

/// What `loop_repeat_strict` is checked with.
pub(super) fn forces_counts_and_steps(
    library: &mut Library,
) -> Supply<(BinaryForce, Specified<Church>, BinaryStep)> {
    let forces = forces(library)?;
    let counted = counts_and_steps(library)?;
    Ok(forces
        .iter()
        .flat_map(|force| {
            counted.iter().map(|(count, step)| (force.clone(), count.clone(), step.clone()))
        })
        .collect())
}

/// Bodies that are handed a number and the state: the sum, which tells
/// whether every number came once, `2 · state + number`, which also tells
/// the order they came in, and the two projections, which tell which was
/// kept.
fn indexed_steps(library: &mut Library) -> Supply<BinaryIndexedStep> {
    let numerals = BinaryNumerals::bind(library)?;
    let store = library.store_mut();
    // λi s. binary_add (binary_double s) i
    let index = store.var(Index::new(1));
    let state = store.var(Index::ZERO);
    let doubled = store.app(numerals.double().term().term(), state);
    let sum = store.app(numerals.add().term().term(), doubled);
    let sum = store.app(sum, index);
    let inner = store.abs(sum);
    let in_order = Specified::new(
        Typed::assume(store.abs(inner)),
        binary(|index: Natural, state: Natural| (state << 1) + index),
    );
    let [first, second] = projections::<Binary>(store);
    Ok(vec![numerals.add(), in_order, first, second])
}

/// What `loop_range` is checked with: bounds of every pattern of bits.
pub(super) fn bounds_and_indexed_steps(
    library: &mut Library,
) -> Supply<(Specified<Binary>, BinaryIndexedStep)> {
    let steps = indexed_steps(library)?;
    let store = library.store_mut();
    let bounds: Vec<Specified<Binary>> = [0, 1, 2, 3, 6, 7, 8, 13]
        .into_iter()
        .map(|bound| Specified::value(Natural::from(bound), store))
        .collect();
    Ok(bounds
        .iter()
        .flat_map(|bound| steps.iter().map(|step| (bound.clone(), step.clone())))
        .collect())
}

/// What `loop_range_strict` is checked with.
pub(super) fn forces_bounds_and_indexed_steps(
    library: &mut Library,
) -> Supply<(BinaryForce, Specified<Binary>, BinaryIndexedStep)> {
    let forces = forces(library)?;
    let ranges = bounds_and_indexed_steps(library)?;
    Ok(forces
        .iter()
        .flat_map(|force| {
            ranges.iter().map(|(bound, step)| (force.clone(), bound.clone(), step.clone()))
        })
        .collect())
}

/// What `loop_each` is checked with: the sample lists.
pub(super) fn lists_and_indexed_steps(
    library: &mut Library,
) -> Supply<(Specified<List<Binary>>, BinaryIndexedStep)> {
    let steps = indexed_steps(library)?;
    let lists = <List<Binary>>::samples(library.store_mut());
    Ok(lists
        .iter()
        .flat_map(|list| steps.iter().map(|step| (list.clone(), step.clone())))
        .collect())
}

/// What `loop_each_strict` is checked with.
pub(super) fn forces_lists_and_indexed_steps(
    library: &mut Library,
) -> Supply<(BinaryForce, Specified<List<Binary>>, BinaryIndexedStep)> {
    let forces = forces(library)?;
    let lists = lists_and_indexed_steps(library)?;
    Ok(forces
        .iter()
        .flat_map(|force| {
            lists.iter().map(|(list, step)| (force.clone(), list.clone(), step.clone()))
        })
        .collect())
}
