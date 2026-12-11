//! A term paired with its meaning.

use lambda_reduce::Fuel;
use lambda_term::TermStore;

use super::agreement::{Disagreement, DisagreementKind};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::typed::{Function, TermType, Typed};

/// A typed term together with the native value it is supposed to mean.
///
/// See the [module documentation](super) for what the pairing is for.
pub struct Specified<T: TermType> {
    term: Typed<T>,
    reference: T::Value,
}

impl<T: TermType> Specified<T> {
    /// States that `term` means `reference`.
    ///
    /// Like [`Typed::assume`] this is a claim, not a proof; unlike a bare
    /// type it is a claim that [`check`](Specified::check) can test.
    #[must_use]
    pub const fn new(term: Typed<T>, reference: T::Value) -> Self {
        Self { term, reference }
    }

    /// The term.
    #[must_use]
    pub const fn term(&self) -> Typed<T> {
        self.term
    }

    /// What the term is supposed to mean.
    #[must_use]
    pub const fn reference(&self) -> &T::Value {
        &self.reference
    }
}

impl<T: TermType> Clone for Specified<T> {
    fn clone(&self) -> Self {
        Self { term: self.term, reference: self.reference.clone() }
    }
}

impl<A: TermType, B: TermType> Specified<Function<A, B>> {
    /// Applies the function to `argument`, as a term and natively.
    #[must_use]
    pub fn apply(&self, argument: &Specified<A>, store: &mut TermStore) -> Specified<B> {
        Specified {
            term: self.term.apply(argument.term, store),
            reference: (self.reference)(argument.reference.clone()),
        }
    }

    /// Applies the function to the canonical term for `value`.
    #[must_use]
    pub fn apply_to(&self, value: A::Value, store: &mut TermStore) -> Specified<B>
    where
        A: Encoding,
    {
        let argument = Specified::value(value, store);
        self.apply(&argument, store)
    }
}

impl<T: Encoding> Specified<T> {
    /// The canonical term for `value`, which means `value` by construction.
    #[must_use]
    pub fn value(value: T::Value, store: &mut TermStore) -> Self {
        Self { term: T::encode(&value, store), reference: value }
    }

    /// Evaluates the term in `library` and compares the result with the
    /// reference.
    ///
    /// # Errors
    ///
    /// Fails if the term has no normal form within `fuel` beta-steps, if its
    /// normal form is not a canonical value of type `T`, or if that value
    /// differs from the reference.
    pub fn check(&self, library: &mut Library, fuel: Fuel) -> Result<(), Disagreement> {
        let disagreement = |kind| Disagreement { component: None, term: self.term.term(), kind };
        let computed = library
            .evaluate(self.term, fuel)
            .map_err(|error| disagreement(DisagreementKind::NoValue(error)))?;
        if computed == self.reference {
            Ok(())
        } else {
            Err(disagreement(DisagreementKind::Different {
                computed: format!("{computed:?}"),
                reference: format!("{:?}", self.reference),
            }))
        }
    }
}
