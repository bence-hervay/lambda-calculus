//! Representative values of each type.

use std::cmp::Ordering;

use lambda_term::TermStore;

use super::native::unary;
use super::specified::Specified;
use crate::number::{Integer, Natural};
use crate::typed::number::Binary;
use crate::typed::{
    Bits, Boolean, Church, Comparison, Decimal, Digit, Fixed, Function, List, Optional, Pair,
    Signed, TermType, Tuple, Typed, Unary, Vector, Word,
};

/// A type with a small set of representative values, edge cases first.
///
/// The samples are what [`Checkable`](super::Checkable) feeds to a function
/// to compare it with its reference. They are deliberately few and small:
/// a function of three arguments is tried on every combination, and some
/// components (exponentiation, factorial) grow quickly.
///
/// A sample is a term with its meaning, not just a value, so a type
/// without canonical terms can have samples too (the functions do).
pub trait Sampled: TermType {
    /// The samples, each as a term in `store` with the value it means.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>>;
}

impl Sampled for Boolean {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        [false, true].map(|value| Specified::value(value, store)).into()
    }
}

impl Sampled for Comparison {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        [Ordering::Less, Ordering::Equal, Ordering::Greater]
            .map(|value| Specified::value(value, store))
            .into()
    }
}

impl Sampled for Church {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        [0, 1, 2, 3, 5].map(|value| Specified::value(value, store)).into()
    }
}

impl Sampled for Binary {
    /// Zero, one, and numbers with every pattern of neighbouring bits:
    /// powers of two, runs of ones that carry, and mixed digits.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        [0, 1, 2, 3, 5, 6, 8, 11].map(|value| Specified::value(Natural::from(value), store)).into()
    }
}

impl Sampled for Bits {
    /// No bits, single bits, and strings that end in zero bits as well as
    /// ones that do not: what tells a string of bits from a numeral.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let strings: [&[bool]; 7] = [
            &[],
            &[false],
            &[true],
            &[false, true],
            &[true, false],
            &[true, true, false, true],
            &[false, true, true, false, false],
        ];
        strings.map(|bits| Specified::value(bits.to_vec(), store)).into()
    }
}

impl<const N: usize> Sampled for Word<N> {
    /// Zero, one, all ones, the top bit alone and everything below it,
    /// and alternating bits: each of those that a word of `N` bits holds,
    /// once.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let width = N as u64;
        let power = |exponent: u64| Natural::one() << exponent;
        let mut values = vec![Natural::zero(), Natural::one()];
        if width > 0 {
            let top = power(width - 1);
            values.extend([power(width).predecessor(), top.predecessor(), top]);
        }
        values.push(Natural::from_bits((0..width).map(|position| position % 2 == 0)));
        values.retain(|value| value.bit_length() <= width);
        distinct(values).into_iter().map(|value| Specified::value(value, store)).collect()
    }
}

/// The integers that serve as samples of [`Signed`]: zero, one and minus
/// one, and numbers of both signs whose magnitudes carry and borrow.
fn signed_samples() -> Vec<Integer> {
    [0, 1, -1, 2, -3, 6, -8, 11].map(Integer::from).into()
}

impl Sampled for Signed {
    /// Zero, one and minus one, and numbers of both signs with every
    /// pattern of neighbouring bits in their magnitudes.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        signed_samples().into_iter().map(|value| Specified::value(value, store)).collect()
    }
}

impl<const S: usize> Sampled for Fixed<S> {
    /// Zero, the smallest step either way, one either way, 1.5 and −2.25
    /// (as far as `S` digits after the point hold them), each once.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let scale = S as u64;
        let units = |numerator: u64, shift: u64| {
            Integer::from((Natural::from(numerator) << scale) >> shift)
        };
        let values = vec![
            Integer::zero(),
            Integer::from(1),
            Integer::from(-1),
            units(1, 0),
            -units(1, 0),
            units(3, 1),
            -units(9, 2),
        ];
        distinct(values).into_iter().map(|value| Specified::value(value, store)).collect()
    }
}

/// `values` without repetitions, in the order of their first occurrence.
fn distinct<V: PartialEq>(values: Vec<V>) -> Vec<V> {
    let mut kept: Vec<V> = Vec::with_capacity(values.len());
    for value in values {
        if !kept.contains(&value) {
            kept.push(value);
        }
    }
    kept
}

impl<A: Sampled, B: Sampled> Sampled for Pair<A, B> {
    /// Each sample of the first type next to a sample of the second, the
    /// second type's samples taken in rotation and starting from its last so
    /// that the two components differ where the types are the same.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let firsts = A::samples(store);
        let seconds = B::samples(store);
        let rotated = seconds.iter().rev().cycle();
        firsts
            .iter()
            .zip(rotated)
            .filter_map(|(first, second)| {
                let fields = [first.term().term(), second.term().term()];
                let pair = crate::encoding::pair::CONSTRUCTORS.construct(0, &fields, store);
                let reference = (first.reference().ok()?.clone(), second.reference().ok()?.clone());
                Some(Specified::new(Typed::assume(pair), reference))
            })
            .collect()
    }
}

impl<A: Sampled> Sampled for Optional<A> {
    /// Nothing, and just the first and the last sample of the content.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        use crate::encoding::optional::{CONSTRUCTORS, JUST, NOTHING};
        let contents = A::samples(store);
        let chosen = contents.first().into_iter().chain(contents.last());
        let mut samples =
            vec![Specified::new(Typed::assume(CONSTRUCTORS.construct(NOTHING, &[], store)), None)];
        for content in chosen {
            let Ok(reference) = content.reference() else { continue };
            let just = CONSTRUCTORS.construct(JUST, &[content.term().term()], store);
            samples.push(Specified::new(Typed::assume(just), Some(reference.clone())));
        }
        samples
    }
}

/// The list of the given samples, with the list of their values; `None` if
/// one of them has no value.
fn listed<A: TermType>(
    chosen: &[&Specified<A>],
    store: &mut TermStore,
) -> Option<(lambda_term::TermId, Vec<A::Value>)> {
    use crate::encoding::list::{CELL, CONSTRUCTORS, EMPTY};
    let mut list = CONSTRUCTORS.construct(EMPTY, &[], store);
    for element in chosen.iter().rev() {
        list = CONSTRUCTORS.construct(CELL, &[element.term().term(), list], store);
    }
    let values: Result<Vec<A::Value>, _> =
        chosen.iter().map(|element| element.reference().cloned()).collect();
    Some((list, values.ok()?))
}

impl<A: Sampled> Sampled for List<A> {
    /// The empty list, a list of one element, the samples of the element
    /// type in reverse, and those samples twice over.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let elements = A::samples(store);
        let single: Vec<&Specified<A>> = elements.first().into_iter().collect();
        let reversed: Vec<&Specified<A>> = elements.iter().rev().collect();
        let doubled: Vec<&Specified<A>> = elements.iter().chain(&elements).collect();
        [Vec::new(), single, reversed, doubled]
            .into_iter()
            .filter_map(|chosen| {
                let (list, values) = listed(&chosen, store)?;
                Some(Specified::new(Typed::assume(list), values))
            })
            .collect()
    }
}

impl<A: Sampled, const N: usize> Sampled for Vector<A, N> {
    /// Up to three vectors, each going round the samples of the element
    /// type from a different start, so that two vectors of one type differ
    /// in every position where the element type has more than one sample.
    /// A vector without elements has one sample, and an element type
    /// without samples none unless the vector is empty.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let elements = A::samples(store);
        let variants = if N == 0 { 1 } else { elements.len().min(3) };
        (0..variants)
            .filter_map(|start| {
                let chosen: Vec<&Specified<A>> =
                    elements.iter().cycle().skip(start).take(N).collect();
                let (list, values) = listed(&chosen, store)?;
                let values: [A::Value; N] = values.try_into().ok()?;
                Some(Specified::new(Typed::assume(list), values))
            })
            .collect()
    }
}

impl<A: Sampled, const N: usize> Sampled for Tuple<A, N> {
    /// Up to three tuples, each going round the samples of the field type
    /// from a different start, as for a [`Vector`].
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let fields = A::samples(store);
        let variants = if N == 0 { 1 } else { fields.len().min(3) };
        (0..variants)
            .filter_map(|start| {
                let chosen: Vec<&Specified<A>> =
                    fields.iter().cycle().skip(start).take(N).collect();
                let terms: Vec<lambda_term::TermId> =
                    chosen.iter().map(|field| field.term().term()).collect();
                let tuple = crate::encoding::tuple::constructors::<N>().construct(0, &terms, store);
                let values: Result<Vec<A::Value>, _> =
                    chosen.iter().map(|field| field.reference().cloned()).collect();
                let values: [A::Value; N] = values.ok()?.try_into().ok()?;
                Some(Specified::new(Typed::assume(tuple), values))
            })
            .collect()
    }
}

impl<A: TermType, B: Sampled> Sampled for Function<A, B> {
    /// Constant functions: `λx. b` for the first two samples `b` of the
    /// result type. A constant function exists at every type and always
    /// terminates, which is what a check that knows nothing but the type
    /// needs; the tests of each component group add functions that look at
    /// their argument.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        B::samples(store)
            .into_iter()
            .take(2)
            .filter_map(|result| {
                let reference = result.reference().ok()?.clone();
                // The result is closed, so it needs no renumbering under
                // the new binder.
                Some(Specified::new(
                    Typed::assume(store.abs(result.term().term())),
                    unary(move |_| reference.clone()),
                ))
            })
            .collect()
    }
}

impl Sampled for Digit {
    /// The first and last digits, one, and one in between.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        [0, 1, 5, 9].map(|value| Specified::value(value, store)).into()
    }
}

impl Sampled for Decimal {
    /// Zero, the largest number of one digit, the smallest of two, and a
    /// number with a zero digit inside.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        [0, 9, 10, 205].map(|value| Specified::value(Natural::from(value), store)).into()
    }
}

impl Sampled for Unary {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        [0, 1, 2, 3, 5].map(|value| Specified::value(value, store)).into()
    }
}
