//! Vectors: lists of a length that is part of their type.
//!
//! A [`Vector<A, N>`] is the [`List`](crate::typed::List) of its entries
//! ([`Represented`](crate::typed::Represented)), so every component for
//! lists works on one. The components here give the operations a vector
//! needs the types that keep the length: `vector_map` is the term of `map`,
//! `vector_zip_with` that of `zip_with` and `vector_sum_with` that of
//! `fold`, typed so that both operands of a zip have the same length and
//! the result has it too.
//!
//! What combines entries takes the operations on them as arguments (the
//! `_with` forms), so that one definition serves Church numerals, binary
//! numerals and signed integers; the `church_`, `binary_` and `integer_`
//! forms are those definitions applied to the operations of a number
//! system.
//!
//! The `fixed_` forms work on [`Fixed<S>`](crate::typed::Fixed) numbers at
//! the scale `s`, given first where it matters. A dot product adds the
//! exact products up as integers of scale `2s` and rounds the sum once
//! (`fixed_rescale_rounded`): one shift a dot product instead of one a
//! product, and one rounding instead of one an entry. It is the exact dot
//! product rounded, and so by design not the sum of rounded products. It
//! costs what `integer_vector_dot` costs and the rescale of the sum, within
//! three beta-steps either way, as the rescale leaves the lowest bits of
//! the sum unbuilt: at the scale `k`, on the entries of the laws,
//! `5k + 39` more. `fixed_vector_argmax` is the term of
//! `integer_vector_argmax`, since numbers of one scale compare as their
//! integers; `fixed_vector_positive_part`, fifteen beta-steps an entry,
//! and `fixed_vector_add` map and zip the integer operations.
//!
//! The walk costs a fixed number of beta-steps per entry besides the
//! operations ([laws](crate::cost::law) in `laws.rs`): `vector_dot_with`
//! twelve, and `vector_argmax_with` twelve plus a binary successor for each
//! position up to the one it returns. The dot product is closed over its
//! operations, so that a product bound once, as the matrix components bind
//! it, unfolds its loop once and is then ten steps an entry.
//!
//! What lost: the dot product that hands its three operations on at every
//! step (the research's draft, and the shape of `fold`) costs three steps
//! more per entry, and the sum of the products of `zip_with` builds the
//! list of products first, for 24 steps an entry against 12. A map and a
//! zip closed over their function would each save one step an entry over
//! `map` and `zip_with`; that is not worth a second definition of each.

pub(super) mod laws;
#[cfg(test)]
pub(super) mod tests;

use lambda_term::TermStore;

use crate::component_group;
use crate::components::{ChurchNumerals, ComponentGroup, Naming};
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::reference::native::{binary, curried, ternary, unary};
use crate::reference::{ReferenceOverflow, Specified, Supply, projections};
use crate::typed::number::Binary;
use crate::typed::{
    Boolean, Church, Fixed, Function, Function2, Function3, Function5, NativeFunction, Signed,
    Vector,
};

/// An operation on entries: an addition, a multiplication.
pub(super) type Operation<A> = Function2<A, A, A>;

/// The operations a sum is checked with: an addition and its zero.
type SumOperations = (Specified<Operation<Church>>, Specified<Church>);

/// The operations a dot product is checked with: an addition, a
/// multiplication and the zero of the addition.
pub(super) type DotOperations =
    (Specified<Operation<Church>>, Specified<Operation<Church>>, Specified<Church>);

component_group! {
    /// Vectors: map, zip, sum, dot product and argmax.
    pub struct Vectors {
        family: "data",
        group: "vector",
        names: Naming::Prefixed(&[
            "vector",
            "church_vector",
            "binary_vector",
            "integer_vector",
            "fixed_vector",
        ]),
        definitions: include_str!("definitions.lam"),
        laws: laws::laws,
    }

    /// A function applied to every entry.
    map<A, B>[N = 3] = "vector_map": Function2<Function<A, B>, Vector<A, N>, Vector<B, N>>
        => binary(|function: NativeFunction<A, B>, vector: [A::Value; N]| {
            try_map(vector, |entry| function(entry))
        });

    /// A function applied to the entries of two vectors at the same
    /// position.
    zip_with<A, B, C>[N = 3] = "vector_zip_with":
        Function3<Function2<A, B, C>, Vector<A, N>, Vector<B, N>, Vector<C, N>>
        => ternary(
            |function: NativeFunction<A, Function<B, C>>,
             left: [A::Value; N],
             right: [B::Value; N]| {
                let mut right = right.into_iter();
                try_map(left, |x| match right.next() {
                    Some(y) => function(x)?(y),
                    None => unreachable!("two vectors of one type have the same length"),
                })
            },
        ), checked with |library: &mut Library| {
            Ok(projections::<Church>(library.store_mut()).map(|projection| (projection,)).into())
        };

    /// The entries added up from the right: `vector_sum_with add zero
    /// [a, b, c]` is `add a (add b (add c zero))`.
    sum_with<A>[N = 3] = "vector_sum_with": Function3<Operation<A>, A, Vector<A, N>, A> => curried(
        |add: NativeFunction<A, Function<A, A>>, zero: A::Value, vector: [A::Value; N]| {
            vector.into_iter().rev().try_fold(zero, |sum, entry| add(entry)?(sum))
        },
    ), checked with sum_operations;

    /// The dot product: the sum of the products of the entries at the same
    /// position, added up from the right, the last onto `zero`.
    dot_with<A>[N = 3] = "vector_dot_with":
        Function5<Operation<A>, Operation<A>, A, Vector<A, N>, Vector<A, N>, A>
        => curried(
            |add: NativeFunction<A, Function<A, A>>,
             multiply: NativeFunction<A, Function<A, A>>,
             zero: A::Value,
             left: [A::Value; N],
             right: [A::Value; N]| {
                left.into_iter().zip(right).rev().try_fold(zero, |sum, (x, y)| {
                    add(multiply(x)?(y)?)?(sum)
                })
            },
        ), checked with dot_operations;

    /// The position of the greatest entry, counted from zero: the first of
    /// several equal ones, and zero for a vector without entries. The
    /// operation says whether its first argument is less than its second.
    /// Checked at a length at which the samples repeat their greatest entry.
    argmax_with<A>[N = 10] = "vector_argmax_with":
        Function2<Function2<A, A, Boolean>, Vector<A, N>, Binary>
        => binary(
            |less: NativeFunction<A, Function<A, Boolean>>, vector: [A::Value; N]| {
                let mut entries = vector.into_iter().enumerate();
                let Some((_, mut best)) = entries.next() else {
                    return Ok(Natural::zero());
                };
                let mut best_position = 0;
                for (position, entry) in entries {
                    if less(best.clone())?(entry.clone())? {
                        (best, best_position) = (entry, position);
                    }
                }
                Ok(Natural::from(best_position as u64))
            },
        ), checked with orders;

    /// The dot product of vectors of Church numerals.
    church_dot[N = 3] = "church_vector_dot":
        Function2<Vector<Church, N>, Vector<Church, N>, Church>
        => binary(|left: [u64; N], right: [u64; N]| {
            left.into_iter()
                .zip(right)
                .try_fold(0_u64, |sum, (x, y)| x.checked_mul(y)?.checked_add(sum))
        });

    /// The dot product of vectors of binary numerals.
    binary_dot[N = 3] = "binary_vector_dot":
        Function2<Vector<Binary, N>, Vector<Binary, N>, Binary>
        => binary(|left: [Natural; N], right: [Natural; N]| {
            left.iter().zip(&right).map(|(x, y)| x * y).sum::<Natural>()
        });

    /// The position of the first greatest Church numeral, as a binary
    /// numeral.
    church_argmax[N = 10] = "church_vector_argmax": Function<Vector<Church, N>, Binary>
        => unary(|vector: [u64; N]| first_greatest(&vector));

    /// The position of the first greatest binary numeral.
    binary_argmax[N = 10] = "binary_vector_argmax": Function<Vector<Binary, N>, Binary>
        => unary(|vector: [Natural; N]| first_greatest(&vector));

    /// The dot product of vectors of signed integers.
    integer_dot[N = 3] = "integer_vector_dot":
        Function2<Vector<Signed, N>, Vector<Signed, N>, Signed>
        => binary(|left: [Integer; N], right: [Integer; N]| {
            left.iter().zip(&right).map(|(x, y)| x * y).sum::<Integer>()
        });

    /// The position of the first greatest signed integer.
    integer_argmax[N = 10] = "integer_vector_argmax": Function<Vector<Signed, N>, Binary>
        => unary(|vector: [Integer; N]| first_greatest(&vector));

    /// `fixed_vector_dot s u v`: the dot product of vectors of scale `s`,
    /// added up exactly and rounded once, to the nearest and a half away
    /// from zero.
    fixed_dot[S = 4, N = 3] = "fixed_vector_dot":
        Function3<Church, Vector<Fixed<S>, N>, Vector<Fixed<S>, N>, Fixed<S>>
        => ternary(|scale: u64, left: [Integer; N], right: [Integer; N]| {
            left.iter().zip(&right).map(|(x, y)| x * y).sum::<Integer>().shift_right_rounded(scale)
        });

    /// The position of the first greatest fixed-point number: the term of
    /// [`integer_argmax`](Self::integer_argmax).
    fixed_argmax[S = 4, N = 10] = "fixed_vector_argmax": Function<Vector<Fixed<S>, N>, Binary>
        => unary(|vector: [Integer; N]| first_greatest(&vector));

    /// Every entry where it is positive and zero elsewhere: the rectifier
    /// of a layer.
    fixed_positive_part[S = 4, N = 3] = "fixed_vector_positive_part":
        Function<Vector<Fixed<S>, N>, Vector<Fixed<S>, N>>
        => unary(|vector: [Integer; N]| {
            vector.map(|entry| if entry.is_negative() { Integer::zero() } else { entry })
        });

    /// The sum of two vectors, entry by entry.
    fixed_add[S = 4, N = 3] = "fixed_vector_add":
        Function2<Vector<Fixed<S>, N>, Vector<Fixed<S>, N>, Vector<Fixed<S>, N>>
        => binary(|left: [Integer; N], right: [Integer; N]| {
            let mut right = right.into_iter();
            left.map(|x| x + right.next().expect("two vectors of one type are equally long"))
        });
}

/// The entries of an array, each through a function that may fail.
pub(super) fn try_map<T, U, const N: usize>(
    entries: [T; N],
    function: impl FnMut(T) -> Result<U, ReferenceOverflow>,
) -> Result<[U; N], ReferenceOverflow> {
    let mapped: Vec<U> = entries.into_iter().map(function).collect::<Result<_, _>>()?;
    match <[U; N]>::try_from(mapped) {
        Ok(array) => Ok(array),
        Err(_) => unreachable!("a map keeps the number of entries"),
    }
}

/// The position of the first greatest entry, or zero if there is none.
fn first_greatest<T: Ord>(entries: &[T]) -> Natural {
    let mut best = 0;
    for (position, entry) in entries.iter().enumerate() {
        if entries[best] < *entry {
            best = position;
        }
    }
    Natural::from(best as u64)
}

/// The operations a sum is checked with: Church addition, truncated
/// subtraction (neither commutative nor associative, so it tells the order
/// of the additions) and the two projections, each with a zero of its own.
fn sum_operations(library: &mut Library) -> Supply<SumOperations> {
    let church = ChurchNumerals::bind(library)?;
    let store = library.store_mut();
    let [first, second] = projections(store);
    let zero = |value: u64, store: &mut TermStore| Specified::value(value, store);
    Ok(vec![
        (church.add(), zero(0, store)),
        (church.subtract(), zero(1, store)),
        (first, zero(2, store)),
        (second, zero(3, store)),
    ])
}

/// The operations a dot product is checked with: Church addition and
/// multiplication, truncated subtraction for both, which tells the order of
/// the operands, and the projections the two ways round, each with a zero
/// of its own.
pub(super) fn dot_operations(library: &mut Library) -> Supply<DotOperations> {
    let church = ChurchNumerals::bind(library)?;
    let store = library.store_mut();
    let [first, second] = projections(store);
    let zero = |value: u64, store: &mut TermStore| Specified::value(value, store);
    Ok(vec![
        (church.add(), church.multiply(), zero(0, store)),
        (church.subtract(), church.subtract(), zero(1, store)),
        (first.clone(), second.clone(), zero(2, store)),
        (second, first, zero(3, store)),
    ])
}

/// The orders an argmax is checked with: less than, which keeps the first
/// of equal entries, at most, which keeps the last, and equality, which is
/// no order at all and keeps the last entry equal to the best so far.
fn orders(library: &mut Library) -> Supply<(Specified<Function2<Church, Church, Boolean>>,)> {
    let church = ChurchNumerals::bind(library)?;
    Ok(vec![(church.less(),), (church.less_or_equal(),), (church.equal(),)])
}
