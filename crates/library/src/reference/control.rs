//! Samples and checks for the markers of control, which have no encoding.

use lambda_reduce::Fuel;
use lambda_term::{Index, TermStore};

use super::agreement::{CheckOptions, Checkable, Disagreement};
use super::sampled::Sampled;
use super::specified::Specified;
use crate::encoding::Encoding;
use crate::library::Library;
use crate::typed::control::Force;
use crate::typed::{Church, TermType, Typed};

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
