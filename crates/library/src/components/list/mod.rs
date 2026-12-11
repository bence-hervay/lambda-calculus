//! Scott lists: sequences of values of one type.
//!
//! A list knows whether it is empty and, if not, its head and its tail, and
//! nothing else: everything that looks at more than the first cell walks the
//! list with [`fix`](super::recursion) and has no normal form on its own.

#[cfg(test)]
mod tests;

use crate::components::group::component_group;
use crate::reference::native::{binary, exact, ternary, unary};
use crate::typed::{
    Binary, Boolean, Church, Function, Function2, Function3, List, NativeFunction, Optional,
};

component_group! {
    /// Building lists, taking them apart and walking them.
    pub struct Lists: "list" from "definitions.lam";

    /// The empty list: `λn c. n`.
    nil<A> = "nil": List<A> => Vec::new();

    /// The list with one more element in front.
    cons<A> = "cons": Function2<A, List<A>, List<A>> => binary(
        |head: A::Value, tail: Vec<A::Value>| std::iter::once(head).chain(tail).collect(),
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
        |list: Vec<A::Value>| list.into_iter().skip(1).collect(),
    );

    /// The number of elements, as a Church numeral.
    length<A> = "length": Function<List<A>, Church> => unary(
        |list: Vec<A::Value>| list.len() as u64,
    );

    /// The elements of the first list followed by those of the second.
    append<A> = "append": Function2<List<A>, List<A>, List<A>> => binary(
        |front: Vec<A::Value>, back: Vec<A::Value>| front.into_iter().chain(back).collect(),
    );

    /// The list of the results of a function on every element.
    map<A, B> = "map": Function2<Function<A, B>, List<A>, List<B>> => binary(
        |function: NativeFunction<A, B>, list: Vec<A::Value>| {
            list.into_iter().map(|element| function(element)).collect()
        },
    );

    /// The right fold: `fold f z [a, b, c]` is `f a (f b (f c z))`.
    fold<A, B> = "fold": Function3<Function2<A, B, B>, B, List<A>, B> => ternary(
        |function: NativeFunction<A, Function<B, B>>, start: B::Value, list: Vec<A::Value>| {
            list.into_iter().rev().fold(start, |folded, element| function(element)(folded))
        },
    );

    /// The list of the results of a function on the elements of two lists
    /// at the same position; as long as the shorter list.
    zip_with<A, B, C> = "zip_with": Function3<Function2<A, B, C>, List<A>, List<B>, List<C>>
        => ternary(
            |function: NativeFunction<A, Function<B, C>>,
             left: Vec<A::Value>,
             right: Vec<B::Value>| {
                left.into_iter().zip(right).map(|(x, y)| function(x)(y)).collect()
            },
        );

    /// The sum of a list of Church numerals.
    church_sum = "church_sum": Function<List<Church>, Church> => unary(sum);

    /// The sum of a list of binary numerals.
    binary_sum = "binary_sum": Function<List<Binary>, Binary> => unary(sum);
}

/// The exact sum of native numbers.
fn sum(numbers: Vec<u64>) -> u64 {
    exact(numbers.into_iter().try_fold(0_u64, u64::checked_add))
}
