//! Representative values of each type.

use std::cmp::Ordering;

use lambda_term::TermStore;

use super::native::unary;
use super::specified::Specified;
use crate::encoding::scott::{self, Fields};
use crate::typed::{
    Binary, Boolean, Church, Comparison, Function, List, Optional, Pair, TermType, Typed,
};

/// A type with a small set of representative values, edge cases first.
///
/// The samples are what [`Checkable`](super::Checkable) feeds to a function
/// to compare it with its reference. They are deliberately few and small:
/// a function of three arguments is tried on every combination, and some
/// components (exponentiation, factorial) grow quickly.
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
        [0, 1, 2, 3, 5, 6, 8, 11].map(|value| Specified::value(value, store)).into()
    }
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
            .map(|(first, second)| {
                let fields = Fields::Two(first.term().term(), second.term().term());
                Specified::new(
                    Typed::assume(scott::construct(1, 0, fields, store)),
                    (first.reference().clone(), second.reference().clone()),
                )
            })
            .collect()
    }
}

impl<A: Sampled> Sampled for Optional<A> {
    /// Nothing, and just the first and the last sample of the content.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let contents = A::samples(store);
        let chosen = contents.first().into_iter().chain(contents.last());
        let mut samples =
            vec![Specified::new(Typed::assume(scott::construct(2, 0, Fields::None, store)), None)];
        for content in chosen {
            let fields = Fields::One(content.term().term());
            samples.push(Specified::new(
                Typed::assume(scott::construct(2, 1, fields, store)),
                Some(content.reference().clone()),
            ));
        }
        samples
    }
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
            .map(|chosen| {
                let mut list = scott::construct(2, 0, Fields::None, store);
                for element in chosen.iter().rev() {
                    let fields = Fields::Two(element.term().term(), list);
                    list = scott::construct(2, 1, fields, store);
                }
                let values = chosen.iter().map(|element| element.reference().clone()).collect();
                Specified::new(Typed::assume(list), values)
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
            .map(|result| {
                let reference = result.reference().clone();
                // The result is closed, so it needs no renumbering under
                // the new binder.
                Specified::new(
                    Typed::assume(store.abs(result.term().term())),
                    unary(move |_| reference.clone()),
                )
            })
            .collect()
    }
}
