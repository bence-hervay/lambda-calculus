//! Tries: tables with a value for every [`Binary`] numeral, which a number
//! computed by the program can read and change.
//!
//! A [`Trie<A>`] is a tree of nodes `λkey. key value zero one`, and a key
//! picks its own way through it, so a lookup is the application of the
//! trie to the key: `trie_get key` is a getter and `trie_set key value` a
//! statement on tries, the shapes of the components a [`StoreLayout`]
//! makes for a variable. Every key has a value: a trie made from a list
//! gives the keys past the end of the list the default it was made with,
//! and so does every key that ends in zero bits, which no numeral is.
//! Because of those defaults a trie has infinitely many nodes, unfolded as
//! far as lookups reach, and no normal form; it is checked through its
//! lookups.
//!
//! ```
//! use lambda_library::reference::Specified;
//! use lambda_library::typed::{Church, Trie};
//! use lambda_library::{Natural, StandardLibrary};
//! use lambda_reduce::Fuel;
//!
//! let StandardLibrary { mut library, components } = StandardLibrary::new();
//! let tries = &components.data.trie;
//! let store = library.store_mut();
//! let table: Specified<Trie<Church>> =
//!     tries.from_list().apply_to(0, store).apply_to(vec![10, 11, 12], store);
//! let one = Natural::from(1_u64);
//! let changed = tries.set().apply_to(one, store).apply_to(99, store).apply(&table, store);
//! // Past the end of the list, every key reads the default.
//! for (key, expected) in [(0_u64, 10), (1, 99), (2, 12), (3, 0), (1000, 0)] {
//!     let store = library.store_mut();
//!     let read = tries.get().apply_to(Natural::from(key), store).apply(&changed, store);
//!     assert_eq!(read.reference(), Ok(&expected));
//!     assert_eq!(library.evaluate(read.term(), Fuel::steps(10_000))?, expected);
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # What it costs
//!
//! A lookup costs two beta-steps for `trie_get`, one for every node it
//! passes and three for every bit of the key to choose its way: `6 + 4k`
//! for a key of `k` bits once the nodes on its way are built, as the
//! research reckoned. The last of 64 entries, at a key of six bits, costs
//! 30. A [`TupleTree`] store reads the last of 64 variables in 16, but at
//! a position known when the program is written; a trie is for positions
//! the program computes. A node of a constant trie is unfolded when a
//! lookup first reaches it, two beta-steps more a bit: `6k + 10`.
//!
//! A write costs fifteen beta-steps a bit more than the lookup after it,
//! `21k + 27` for the two on the constant trie, and a strict write
//! fourteen, `20k + 27`. Making a trie from a list costs nothing until a
//! lookup splits the list along its way: 13 to 15 beta-steps an entry for
//! the first lookup of the last of 32 to 64 entries.
//!
//! In a loop that forces the root of the trie at every round, strict
//! writes leave nothing behind: 93 objects survive however many writes
//! there were (92 without closed sharing). A lazy write that is never read
//! keeps its way suspended, about 7 objects a write (14 without closed
//! sharing), until a lookup passes it.
//!
//! A trie is not a [`StoreLayout`]: a layout's stores are checked by their
//! normal forms, and a trie with a default has none.
//!
//! [`TupleTree`]: crate::components::control::state::store::TupleTree
//! [`StoreLayout`]: crate::components::control::state::store::StoreLayout
//!
//! # What lost
//!
//! Measured when the group was designed, and again when the machine
//! learned to keep through a collection only what code that can still
//! run can use; not kept:
//!
//! * Filling the constant trie with one write an entry, as the research
//!   made a trie from a list: 48 beta-steps an entry for the first lookup
//!   of the last of 64, where splitting the list costs 13.
//! * The constant trie made of `_trie_node` nodes: nine beta-steps a bit
//!   on a first lookup instead of six. Made by self-application,
//!   `(λs. s s)`, five, but every lookup unfolds it again: 36 beta-steps
//!   for a second lookup of a six-bit key instead of 30.
//! * The nodes of a strict write handed to the closed constructor
//!   `_trie_node`: three beta-steps a bit more for every node a lookup
//!   reads, and the same memory. Before the machine kept only what code
//!   can reach, a node written out in place held the scope it was built
//!   in, about 65 objects of what a strict write replaced, and lost.
//! * The nodes of a lazy write written out in place: three beta-steps a
//!   bit less for the first lookup, but such a node suspends its subtrie
//!   again for every lookup that passes it, which then pays the walk anew
//!   (124 beta-steps for two more lookups of an eight-bit key, against
//!   37), and it keeps about 9 objects an unread write instead of 7.
//! * A strict write whose recursion is closed and takes the value along:
//!   a beta-step a bit more. A lazy write that hands its value down the
//!   walk: a beta-step a bit more, and about 8 objects an unread write
//!   instead of 7, though 13 instead of 14 without closed sharing.
//! * The trie first and the key after, as in the research: the same cost.
//!   With the key first, `trie_get key` is a getter and `trie_set key
//!   value` a statement.

mod check;
mod laws;
#[cfg(test)]
mod tests;

use std::rc::Rc;

use crate::component_group;
use crate::components::{ChurchNumerals, ComponentGroup, Naming};
use crate::library::Library;
use crate::number::Natural;
use crate::reference::native::{binary, ternary, unary};
use crate::reference::{ReferenceOverflow, Sampled, Specified, Supply};
use crate::typed::control::Force;
use crate::typed::number::Binary;
use crate::typed::{Church, Function, Function2, Function3, List, Matrix, NativeFunction};
use crate::typed::{TermType, Trie, Vector};

component_group! {
    /// Tries: tables keyed by binary numerals, read and written by keys a
    /// program computes.
    pub struct Tries {
        family: "data",
        group: "trie",
        names: Naming::Prefixed(&["trie"]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// `trie_constant default`: the trie of `default` at every key.
    constant<A> = "trie_constant": Function<A, Trie<A>>
        => unary(|default: A::Value| table::<A>(default, Vec::new()));

    /// `trie_get key trie`: the value at `key`.
    get<A> = "trie_get": Function2<Binary, Trie<A>, A>
        => binary(|key: Natural, trie: NativeFunction<Binary, A>| trie(key));

    /// `trie_set key value trie`: the trie with `value` at `key` and every
    /// other key as it was. Lazy: the nodes below the root are built when
    /// a lookup first passes them.
    set<A> = "trie_set": Function3<Binary, A, Trie<A>, Trie<A>>
        => ternary(|key: Natural, value: A::Value, trie: NativeFunction<Binary, A>| {
            changed::<A>(key, trie, move |_| Ok(value.clone()))
        });

    /// `trie_set_strict key value trie`: the same trie, built down to `key`
    /// as soon as its root is forced, so that a loop that forces it every
    /// round keeps no write suspended.
    set_strict<A> = "trie_set_strict": Function3<Binary, A, Trie<A>, Trie<A>>
        => ternary(|key: Natural, value: A::Value, trie: NativeFunction<Binary, A>| {
            changed::<A>(key, trie, move |_| Ok(value.clone()))
        });

    /// `trie_modify key function trie`: the trie with `function` applied to
    /// the value at `key`. Lazy, as [`set`](Self::set) is.
    modify<A> = "trie_modify": Function3<Binary, Function<A, A>, Trie<A>, Trie<A>>
        => ternary(|key: Natural, function: NativeFunction<A, A>, trie: NativeFunction<Binary, A>| {
            changed::<A>(key, trie, move |value| function(value))
        }),
        checked with changes;

    /// `trie_force trie next`: `next`, once the root of the trie is built.
    force<A> = "trie_force": Force<Trie<A>> => ();

    /// `trie_from_list default list`: the elements of the list at the keys
    /// 0, 1, 2, … and `default` at every other key.
    from_list<A> = "trie_from_list": Function2<A, List<A>, Trie<A>>
        => binary(|default: A::Value, entries: Vec<A::Value>| table::<A>(default, entries));

    /// `trie_from_rows default rows`: the rows of a matrix at the keys 0, 1,
    /// 2, … and the row `default` at every other key. The same term as
    /// [`from_list`](Self::from_list).
    from_rows<A>[M = 3, N = 2] = "trie_from_rows":
        Function2<Vector<A, N>, Matrix<A, M, N>, Trie<Vector<A, N>>>
        => binary(|default: [A::Value; N], rows: [[A::Value; N]; M]| {
            table::<Vector<A, N>>(default, rows.into())
        });

    /// `trie_to_list n trie`: the values at the keys 0 to `n − 1`.
    to_list<A> = "trie_to_list": Function2<Church, Trie<A>, List<A>>
        => binary(|count: u64, trie: NativeFunction<Binary, A>| {
            (0..count).map(|key| trie(Natural::from(key))).collect::<Result<Vec<_>, _>>()
        });
}

/// The meaning of a trie with `entries` at the keys 0, 1, 2, … and
/// `default` at every other key.
fn table<A: TermType>(default: A::Value, entries: Vec<A::Value>) -> NativeFunction<Binary, A> {
    Rc::new(move |key: Natural| {
        let entry = usize::try_from(&key).ok().and_then(|position| entries.get(position));
        Ok(entry.unwrap_or(&default).clone())
    })
}

/// The meaning of `trie` with the value at `key` replaced by what `change`
/// makes of it.
fn changed<A: TermType>(
    key: Natural,
    trie: NativeFunction<Binary, A>,
    change: impl Fn(A::Value) -> Result<A::Value, ReferenceOverflow> + 'static,
) -> NativeFunction<Binary, A> {
    Rc::new(move |asked: Natural| if asked == key { change(trie(asked)?) } else { trie(asked) })
}

/// A key and a change to the value there, as [`modify`](Tries::modify) is
/// handed them.
type Change = (Specified<Binary>, Specified<Function<Church, Church>>);

/// The keys and functions [`modify`](Tries::modify) is checked with: the
/// successor, which shows the value it was handed, and a constant, at every
/// sample key.
fn changes(library: &mut Library) -> Supply<Change> {
    let successor = ChurchNumerals::bind(library)?.successor();
    let store = library.store_mut();
    let constants = <Function<Church, Church>>::samples(store);
    let functions: Vec<_> =
        std::iter::once(successor).chain(constants.into_iter().take(1)).collect();
    let keys = Binary::samples(store);
    Ok(keys
        .iter()
        .flat_map(|key| functions.iter().map(move |function| (key.clone(), function.clone())))
        .collect())
}
