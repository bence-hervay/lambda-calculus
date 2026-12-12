//! Samples and checks for the markers of control, which have no encoding.

use std::rc::Rc;

use lambda_reduce::Fuel;
use lambda_term::{Index, TermStore};

use super::agreement::{CheckOptions, Checkable, Disagreement};
use super::sampled::Sampled;
use super::specified::Specified;
use crate::encoding::Encoding;
use crate::library::Library;
use crate::typed::control::{Escapable, Force, Statement};
use crate::typed::{Church, Function, TermType, Typed};

impl<S: TermType> Sampled for Force<S> {
    /// The force that evaluates nothing, `λvalue next. next`: the one force
    /// that exists at every type.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let next = store.var(Index::ZERO);
        let inner = store.abs(next);
        vec![Specified::new(Typed::assume(store.abs(inner)), ())]
    }
}

impl<S: Sampled> Checkable for Force<S> {
    /// A force is observed by what it is: `force value next` is `next`, for
    /// every sample `value` of `S` and a numeral as `next`. How far it
    /// evaluates is a matter of cost, which the tests of each force measure.
    fn check_with(
        specified: &Specified<Self>,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<usize, Disagreement> {
        const NEXT: u64 = 3;
        let mut evaluations = 0;
        for value in S::samples(library.store_mut()) {
            let store = library.store_mut();
            let next = Church::encode(&NEXT, store).term();
            let forced = store.app(specified.term().term(), value.term().term());
            let observed = store.app(forced, next);
            let reference = specified.reference().and(value.reference()).map(|_| NEXT);
            let observed = Specified::<Church>::from_parts(Typed::assume(observed), reference);
            evaluations += Church::check_with(&observed, library, fuel, options)?;
        }
        Ok(evaluations)
    }
}

impl<S: Sampled> Sampled for Statement<S> {
    /// The samples of functions from states to states.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        <Function<S, S>>::samples(store)
            .into_iter()
            .map(|function| {
                let reference = function.reference().cloned();
                Specified::from_parts(function.term().assume_represents(), reference)
            })
            .collect()
    }
}

impl<S: Sampled + Checkable> Checkable for Statement<S> {
    /// A statement is checked as the function it is, on the samples of
    /// the states.
    fn check_with(
        specified: &Specified<Self>,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<usize, Disagreement> {
        <Function<S, S>>::check_with(&specified.representation(), library, fuel, options)
    }
}

impl<S: Sampled> Sampled for Escapable<S> {
    /// The statement that goes on with the rest, `λnext. next`, and the
    /// statements that skip the rest and end in a sample state.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let next = store.var(Index::ZERO);
        let skip: Specified<Self> = Specified::new(Typed::assume(store.abs(next)), Rc::new(Ok));
        let exits =
            <Function<Statement<S>, Statement<S>>>::samples(store).into_iter().map(|function| {
                let reference = function.reference().cloned();
                Specified::from_parts(function.term().assume_represents(), reference)
            });
        std::iter::once(skip).chain(exits).collect()
    }
}

impl<S: Sampled + Checkable> Checkable for Escapable<S> {
    /// An escapable statement is checked as the function it is, on the
    /// samples of the statements that may follow it.
    fn check_with(
        specified: &Specified<Self>,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<usize, Disagreement> {
        <Function<Statement<S>, Statement<S>>>::check_with(
            &specified.representation(),
            library,
            fuel,
            options,
        )
    }
}
