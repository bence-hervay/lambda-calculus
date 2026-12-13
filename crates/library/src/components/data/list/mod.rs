//! Scott lists: sequences of values of one type.
//!
//! A list knows whether it is empty and, if not, its head and its tail, and
//! nothing else: everything that looks at more than the first cell walks the
//! list with [`fix`](crate::components::recursion) and has no normal form on its own.
//!
//! Every walk costs a fixed number of beta-steps per element, besides what
//! its operation costs ([laws](crate::cost::law) in `laws.rs`): `reverse`
//! ten, `fold_left` nine, `index` and `drop` five per position they pass,
//! `take` eight per element it copies.
//! `binary_length` adds a binary successor per element, twelve steps and
//! six more for every bit it carries through, which follows no polynomial:
//! from 17 to 19.5 steps an element in all, a law of bounds.
//!
//! What lost: `reverse` as a left fold of `cons` with its arguments
//! exchanged costs three steps more per element than the direct loop, and
//! counting in binary with an accumulator one more per element than
//! counting on the way back; counting in unary and converting costs four
//! more. An `index` that lets the Church numeral drive a loop which stops
//! at the end of the list costs one step more per position than taking the
//! tail `i` times, which only pays off for indices far past the end.

mod laws;
#[cfg(test)]
mod tests;

use crate::component_group;
use crate::components::{ChurchNumerals, ComponentGroup, Naming};
use crate::library::Library;
use crate::number::Natural;
use crate::reference::native::{binary, curried, ternary, unary};
use crate::reference::{ReferenceOverflow, Specified, Supply, projections};
use crate::typed::number::Binary;
use crate::typed::{
    Boolean, Church, Function, Function2, Function3, List, NativeFunction, Optional,
};

component_group! {
    /// Building lists, taking them apart and walking them.
    pub struct Lists {
        family: "data",
        group: "list",
        names: Naming::Prelude,
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// The empty list: `λn c. n`.
    nil<A> = "nil": List<A> => Vec::new();

    /// The list with one more element in front.
    cons<A> = "cons": Function2<A, List<A>, List<A>> => binary(
        |head: A::Value, tail: Vec<A::Value>| std::iter::once(head).chain(tail).collect::<Vec<_>>(),
    );

    /// Whether a list has no elements.
    is_empty<A> = "is_empty": Function<List<A>, Boolean> => unary(
        |list: Vec<A::Value>| list.is_empty(),
    );

    /// The first element of a list, if it has one.
    head<A> = "head": Function<List<A>, Optional<A>> => unary(
        |list: Vec<A::Value>| list.into_iter().next(),
    );

    /// The list without its first element; the tail of the empty list is
    /// empty.
    tail<A> = "tail": Function<List<A>, List<A>> => unary(
        |list: Vec<A::Value>| list.into_iter().skip(1).collect::<Vec<_>>(),
    );

    /// The number of elements, as a Church numeral.
    length<A> = "length": Function<List<A>, Church> => unary(
        |list: Vec<A::Value>| list.len() as u64,
    );

    /// The elements of the first list followed by those of the second.
    append<A> = "append": Function2<List<A>, List<A>, List<A>> => binary(
        |front: Vec<A::Value>, back: Vec<A::Value>| front.into_iter().chain(back).collect::<Vec<_>>(),
    );

    /// The list of the results of a function on every element.
    map<A, B> = "map": Function2<Function<A, B>, List<A>, List<B>> => binary(
        |function: NativeFunction<A, B>, list: Vec<A::Value>| {
            list.into_iter()
                .map(|element| function(element))
                .collect::<Result<Vec<B::Value>, ReferenceOverflow>>()
        },
    );

    /// The right fold: `fold f z [a, b, c]` is `f a (f b (f c z))`.
    fold<A, B> = "fold": Function3<Function2<A, B, B>, B, List<A>, B> => ternary(
        |function: NativeFunction<A, Function<B, B>>, start: B::Value, list: Vec<A::Value>| {
            list.into_iter().rev().try_fold(start, |folded, element| function(element)?(folded))
        },
    );

    /// The list of the results of a function on the elements of two lists
    /// at the same position; as long as the shorter list.
    zip_with<A, B, C> = "zip_with": Function3<Function2<A, B, C>, List<A>, List<B>, List<C>>
        => ternary(
            |function: NativeFunction<A, Function<B, C>>,
             left: Vec<A::Value>,
             right: Vec<B::Value>| {
                left.into_iter()
                    .zip(right)
                    .map(|(x, y)| function(x)?(y))
                    .collect::<Result<Vec<C::Value>, ReferenceOverflow>>()
            },
        );

    /// The sum of a list of Church numerals.
    church_sum = "church_sum": Function<List<Church>, Church> => unary(
        |numbers: Vec<u64>| numbers.into_iter().try_fold(0_u64, u64::checked_add),
    );

    /// The sum of a list of binary numerals.
    binary_sum = "binary_sum": Function<List<Binary>, Binary> => unary(
        |numbers: Vec<Natural>| numbers.into_iter().sum::<Natural>(),
    );

    /// The elements in the opposite order.
    reverse<A> = "reverse": Function<List<A>, List<A>> => unary(
        |list: Vec<A::Value>| list.into_iter().rev().collect::<Vec<_>>(),
    );

    /// The left fold: `fold_left f z [a, b, c]` is `f (f (f z a) b) c`.
    /// Checked with the projections and with truncated subtraction, which
    /// tell it from the right fold.
    fold_left<A, B> = "fold_left": Function3<Function2<B, A, B>, B, List<A>, B> => curried(
        |function: NativeFunction<B, Function<A, B>>, start: B::Value, list: Vec<A::Value>| {
            list.into_iter().try_fold(start, |folded, element| function(folded)?(element))
        },
    ), checked with left_folded;

    /// The number of elements, as a binary numeral.
    binary_length<A> = "binary_length": Function<List<A>, Binary> => unary(
        |list: Vec<A::Value>| Natural::from(list.len() as u64),
    );

    /// The element at a position counted from zero, given as a Church
    /// numeral, or nothing if the list is not that long.
    index<A> = "index": Function2<List<A>, Church, Optional<A>> => binary(
        |list: Vec<A::Value>, position: u64| {
            usize::try_from(position).ok().and_then(|position| list.into_iter().nth(position))
        },
    );

    /// The first elements of a list, as many as a Church numeral says, or
    /// all of them if there are fewer.
    take<A> = "take": Function2<Church, List<A>, List<A>> => binary(
        |count: u64, list: Vec<A::Value>| {
            let count = usize::try_from(count).unwrap_or(usize::MAX);
            list.into_iter().take(count).collect::<Vec<_>>()
        },
    );

    /// A list without its first elements, as many as a Church numeral
    /// says; the empty list if it has no more.
    drop<A> = "drop": Function2<Church, List<A>, List<A>> => binary(
        |count: u64, list: Vec<A::Value>| {
            let count = usize::try_from(count).unwrap_or(usize::MAX);
            list.into_iter().skip(count).collect::<Vec<_>>()
        },
    );
}

/// The operations a left fold of Church numerals is checked with: the two
/// projections, which keep the start or the last element, and truncated
/// subtraction, which is neither commutative nor associative.
fn left_folded(library: &mut Library) -> Supply<(Specified<Function2<Church, Church, Church>>,)> {
    let subtract = ChurchNumerals::bind(library)?.subtract();
    let [first, second] = projections(library.store_mut());
    Ok(vec![(first,), (second,), (subtract,)])
}
