//! The operations, expressions and setters the components of the group are
//! checked with, on binary numerals standing for the store.
//!
//! The samples of a function are constant functions, which would not show
//! whether an operation is handed its arguments in order; the checks hand
//! the components functions from the library that do.

use lambda_term::{Index, TermId, TermStore};

use super::value::Array;
use crate::components::{
    BinaryArithmetic, BinaryNumerals, ComponentGroup, Forces, Optionals, Pairs,
};
use crate::library::{Library, LoadError};
use crate::number::Natural;
use crate::reference::native::{curried, unary as native_unary};
use crate::reference::{Sampled, Specified};
use crate::typed::control::Force;
use crate::typed::number::Binary;
use crate::typed::{Function, Function2, NativeFunction, Optional, TermType, Trie, Typed};

/// The arguments a check supplies, one tuple for each application, or why
/// the library could not supply them.
type Supply<Arguments> = Result<Vec<Arguments>, LoadError>;

/// A function of a binary numeral.
type Unary = Specified<Function<Binary, Binary>>;

/// A function of two binary numerals.
type Binary2 = Specified<Function2<Binary, Binary, Binary>>;

/// Functions of one numeral whose results tell them apart: the successor,
/// doubling and halving.
fn unary(library: &Library) -> Result<[Unary; 3], LoadError> {
    let numerals = BinaryNumerals::bind(library)?;
    Ok([numerals.successor(), numerals.double(), numerals.halve()])
}

/// Subtraction, which shows the order of its arguments, and addition.
fn binary(library: &Library) -> Result<[Binary2; 2], LoadError> {
    Ok([BinaryArithmetic::bind(library)?.subtract(), BinaryNumerals::bind(library)?.add()])
}

/// Every operation of one numeral with every expression.
pub(super) fn applications(library: &mut Library) -> Supply<(Unary, Unary)> {
    let functions = unary(library)?;
    Ok(functions
        .iter()
        .flat_map(|operation| functions.iter().map(move |a| (operation.clone(), a.clone())))
        .collect())
}

/// Every operation of two numerals with every two different expressions.
pub(super) fn binary_applications(library: &mut Library) -> Supply<(Binary2, Unary, Unary)> {
    let functions = unary(library)?;
    let operations = binary(library)?;
    let mut supply = Vec::new();
    for operation in &operations {
        for a in &functions {
            for b in functions.iter().filter(|b| b.term() != a.term()) {
                supply.push((operation.clone(), a.clone(), b.clone()));
            }
        }
    }
    Ok(supply)
}

/// Every setter, a function of a value and the store, with every
/// expression.
pub(super) fn assignments(library: &mut Library) -> Supply<(Binary2, Unary)> {
    let functions = unary(library)?;
    let setters = binary(library)?;
    Ok(setters
        .iter()
        .flat_map(|set| functions.iter().map(move |expression| (set.clone(), expression.clone())))
        .collect())
}

/// The same, with the force of a numeral.
pub(super) fn strict_assignments(
    library: &mut Library,
) -> Supply<(Specified<Force<Binary>>, Binary2, Unary)> {
    let force = Forces::bind(library)?.binary();
    Ok(assignments(library)?
        .into_iter()
        .map(|(set, expression)| (force.clone(), set, expression))
        .collect())
}

/// The key of a trie at an index: the index itself, as the key of a
/// natural number, or nothing, as for an integer below zero.
type Key = Specified<Function<Binary, Optional<Binary>>>;

/// The getter of an array's variable in a store of one numeral.
type ArrayGetter = Specified<Function<Binary, Array<Binary>>>;

/// The setter of an array's variable in a store of one numeral.
type ArraySetter = Specified<Function2<Array<Binary>, Binary, Binary>>;

/// The meaning of a function of the library, which has one.
fn meaning<T: TermType>(function: &Specified<T>) -> T::Value {
    function.reference().cloned().expect("a function of the library has a meaning")
}

/// `some`, and `λindex. none`, which has no key for any index.
fn keys(library: &mut Library) -> Result<[Key; 2], LoadError> {
    let optionals = Optionals::bind(library)?;
    let none = optionals.none::<Binary>().term().term();
    let store = library.store_mut();
    let nothing =
        Specified::new(Typed::assume(store.abs(none)), native_unary(|_: Natural| None::<Natural>));
    Ok([optionals.some::<Binary>(), nothing])
}

/// Arrays of a few lengths on the sample tries: shorter than the entries
/// of a trie, as long, and longer.
fn arrays(library: &mut Library) -> Result<Vec<Specified<Array<Binary>>>, LoadError> {
    let pair = Pairs::bind(library)?.pair::<Trie<Binary>, Binary>();
    let store = library.store_mut();
    let tries = <Trie<Binary> as Sampled>::samples(store);
    let mut arrays = Vec::new();
    for trie in &tries {
        for length in [0_u64, 4, 6] {
            let length = Specified::<Binary>::value(Natural::from(length), store);
            arrays.push(pair.apply(trie, store).apply(&length, store));
        }
    }
    Ok(arrays)
}

/// The constant getter of each array.
fn getters(library: &mut Library) -> Result<Vec<ArrayGetter>, LoadError> {
    let arrays = arrays(library)?;
    let store = library.store_mut();
    Ok(arrays
        .iter()
        .map(|array| {
            let value = meaning(array);
            let term = store.abs(array.term().term());
            Specified::new(Typed::assume(term), native_unary(move |_: Natural| value.clone()))
        })
        .collect())
}

/// What a setter of [`setter`] computes the key it reads at from.
#[derive(Clone, Copy)]
enum ReadAt {
    /// The store.
    Store,
    /// The new length of the array.
    Length,
}

/// `λarray s. array (λtrie length. binary_add (trie (at s)) length)`, or
/// with `at length` for the key: the setter that makes the store the
/// element at that key plus the length, so that the store shows both.
fn setter(library: &mut Library, at: &Unary, read_at: ReadAt) -> Result<ArraySetter, LoadError> {
    let add = BinaryNumerals::bind(library)?.add();
    let (add_meaning, at_meaning) = (meaning(&add), meaning(at));
    let term = setter_term(library.store_mut(), add.term().term(), at.term().term(), read_at);
    let reference = curried(
        move |(trie, length): (NativeFunction<Binary, Binary>, Natural), state: Natural| {
            let from = match read_at {
                ReadAt::Store => state,
                ReadAt::Length => length.clone(),
            };
            let element = trie(at_meaning(from)?)?;
            add_meaning(element)?(length)
        },
    );
    Ok(Specified::new(Typed::assume(term), reference))
}

/// The term of [`setter`], for the closed terms `add` and `at`.
fn setter_term(store: &mut TermStore, add: TermId, at: TermId, read_at: ReadAt) -> TermId {
    // Under λarray λs λtrie λlength: length 0, trie 1, s 2; the array is
    // applied under λarray λs alone, where it is 1.
    let [length, trie, state, array] = [0, 1, 2, 1].map(|index| store.var(Index::new(index)));
    let from = match read_at {
        ReadAt::Store => state,
        ReadAt::Length => length,
    };
    let key = store.app(at, from);
    let element = store.app(trie, key);
    let sum = store.app_many(add, [element, length]);
    let selector = store.abs(sum);
    let selector = store.abs(selector);
    let body = store.app(array, selector);
    let body = store.abs(body);
    store.abs(body)
}

/// Every key, zero and getter with every index function: an element is
/// read at a key the index computes from the store.
pub(super) fn elements(
    library: &mut Library,
) -> Supply<(Key, Specified<Binary>, ArrayGetter, Unary)> {
    let keys = keys(library)?;
    let getters = getters(library)?;
    let indices = unary(library)?;
    let zero = Specified::<Binary>::value(Natural::from(7_u64), library.store_mut());
    let mut supply = Vec::new();
    for key in &keys {
        for get in &getters {
            for index in &indices {
                supply.push((key.clone(), zero.clone(), get.clone(), index.clone()));
            }
        }
    }
    Ok(supply)
}

/// Every key and getter with every index function, each with the setter
/// that reads the array back at the key the index function computes, so
/// that the store shows the element written and the length.
pub(super) fn writes(library: &mut Library) -> Supply<(Key, ArrayGetter, ArraySetter, Unary)> {
    let keys = keys(library)?;
    let getters = getters(library)?;
    let indices = unary(library)?;
    let mut supply = Vec::new();
    for index in &indices {
        let set = setter(library, index, ReadAt::Store)?;
        for key in &keys {
            for get in &getters {
                supply.push((key.clone(), get.clone(), set.clone(), index.clone()));
            }
        }
    }
    Ok(supply)
}

/// The force of a numeral, every key and getter, and the setters that
/// read the array back at the store and at its last index, where an index
/// that is sampled, and so constant, writes when it lengthens the array.
pub(super) fn strict_writes(
    library: &mut Library,
) -> Supply<(Specified<Force<Binary>>, Key, ArrayGetter, ArraySetter)> {
    let force = Forces::bind(library)?.binary();
    let keys = keys(library)?;
    let getters = getters(library)?;
    let numerals = BinaryNumerals::bind(library)?;
    let identity = {
        let store = library.store_mut();
        let identity = store.var(Index::ZERO);
        Specified::new(Typed::assume(store.abs(identity)), native_unary(|value: Natural| value))
    };
    let setters = [
        setter(library, &identity, ReadAt::Store)?,
        setter(library, &numerals.predecessor(), ReadAt::Length)?,
    ];
    let mut supply = Vec::new();
    for key in &keys {
        for get in &getters {
            for set in &setters {
                supply.push((force.clone(), key.clone(), get.clone(), set.clone()));
            }
        }
    }
    Ok(supply)
}

/// The sample arrays, of a few lengths: read out, an array is as long as
/// its length says.
pub(super) fn read_out(library: &mut Library) -> Supply<(Specified<Array<Binary>>,)> {
    Ok(arrays(library)?.into_iter().map(|array| (array,)).collect())
}
