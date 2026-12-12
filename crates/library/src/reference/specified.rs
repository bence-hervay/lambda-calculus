//! A term paired with its meaning.

use lambda_reduce::Fuel;
use lambda_term::{Depth, TermStore};

use super::agreement::{CheckOptions, Disagreement, DisagreementKind, TermForm};
use super::argument::NativeArgument;
use super::overflow::ReferenceOverflow;
use crate::encoding::Encoding;
use crate::library::Library;
use crate::typed::{Function, Represented, TermType, Typed};

/// A typed term together with the native value it is supposed to mean.
///
/// See the [module documentation](super) for what the pairing is for.
pub struct Specified<T: TermType> {
    term: Typed<T>,
    reference: Result<T::Value, ReferenceOverflow>,
}

impl<T: TermType> Specified<T> {
    /// States that `term` means `reference`.
    ///
    /// Like [`Typed::assume`] this is a claim, not a proof; unlike a bare
    /// type it is a claim that [`check`](Specified::check) can test.
    #[must_use]
    pub const fn new(term: Typed<T>, reference: T::Value) -> Self {
        Self { term, reference: Ok(reference) }
    }

    /// A term with whatever its native counterpart came to.
    pub(crate) const fn from_parts(
        term: Typed<T>,
        reference: Result<T::Value, ReferenceOverflow>,
    ) -> Self {
        Self { term, reference }
    }

    /// The term.
    #[must_use]
    pub const fn term(&self) -> Typed<T> {
        self.term
    }

    /// What the term is supposed to mean.
    ///
    /// # Errors
    ///
    /// Fails if the term is an application whose native counterpart could
    /// not hold its result. The term is still there, and may be right.
    pub const fn reference(&self) -> Result<&T::Value, ReferenceOverflow> {
        match &self.reference {
            Ok(reference) => Ok(reference),
            Err(overflow) => Err(*overflow),
        }
    }
}

impl<T: TermType> Clone for Specified<T> {
    fn clone(&self) -> Self {
        Self { term: self.term, reference: self.reference.clone() }
    }
}

impl<A: TermType, B: TermType> Specified<Function<A, B>> {
    /// Applies the function to `argument`, as a term and natively.
    ///
    /// The term is always built. Where the native function cannot hold its
    /// result, or the function or the argument already lack a reference,
    /// the application has no reference either
    /// ([`reference`](Specified::reference) says so); nothing here panics.
    #[must_use]
    pub fn apply(&self, argument: &Specified<A>, store: &mut TermStore) -> Specified<B> {
        let reference = match (&self.reference, &argument.reference) {
            (Ok(function), Ok(argument)) => function(argument.clone()),
            (Err(overflow), _) | (Ok(_), Err(overflow)) => Err(*overflow),
        };
        Specified { term: self.term.apply(argument.term, store), reference }
    }

    /// Applies the function to the canonical term for `value`, which may
    /// be written as a machine number where the native value is a
    /// [`Natural`](crate::number::Natural).
    #[must_use]
    pub fn apply_to(
        &self,
        value: impl NativeArgument<A::Value>,
        store: &mut TermStore,
    ) -> Specified<B>
    where
        A: Encoding,
    {
        let argument = Specified::value(value.into_native(), store);
        self.apply(&argument, store)
    }
}

impl<T: Represented> Specified<T> {
    /// The same term with the same meaning, seen as a term of the type that
    /// represents `T`. See [`Typed::representation`].
    #[must_use]
    pub fn representation(&self) -> Specified<T::Representation> {
        Specified {
            term: self.term.representation(),
            reference: self.reference.clone().map(T::represent),
        }
    }
}

impl<T: Encoding> Specified<T> {
    /// The canonical term for `value`, which means `value` by construction.
    #[must_use]
    pub fn value(value: T::Value, store: &mut TermStore) -> Self {
        Self { term: T::encode(&value, store), reference: Ok(value) }
    }

    /// Evaluates the term in `library` and compares the result with the
    /// reference.
    ///
    /// # Errors
    ///
    /// Fails if there is no reference to compare with
    /// ([`DisagreementKind::ReferenceOverflow`]; nothing is evaluated then),
    /// if the term has no normal form within `fuel` beta-steps, if its
    /// normal form is not a canonical value of type `T`, or if that value
    /// differs from the reference.
    pub fn check(&self, library: &mut Library, fuel: Fuel) -> Result<(), Disagreement> {
        self.check_with(library, fuel, CheckOptions::default())
    }

    /// [`check`](Self::check) with a choice of the form in which the term
    /// is evaluated.
    ///
    /// # Errors
    ///
    /// Fails as [`check`](Self::check) does, and if the term is to be
    /// linked and is not closed.
    pub fn check_with(
        &self,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<(), Disagreement> {
        let disagreement = |kind| Disagreement { component: None, term: self.term.term(), kind };
        let reference = self
            .reference()
            .map_err(|overflow| disagreement(DisagreementKind::ReferenceOverflow(overflow)))?;
        let evaluated = match options.form {
            TermForm::Spliced => self.term,
            TermForm::Linked => {
                let free_depth = library.store().free_depth(self.term.term());
                if free_depth != Depth::ZERO {
                    return Err(disagreement(DisagreementKind::NotClosed { free_depth }));
                }
                Typed::assume(library.link(self.term.term()).term)
            }
        };
        let computed = library
            .evaluate(evaluated, fuel)
            .map_err(|error| disagreement(DisagreementKind::NoValue(Box::new(error))))?;
        if computed == *reference {
            Ok(())
        } else {
            Err(disagreement(DisagreementKind::Different {
                computed: format!("{computed:?}"),
                reference: format!("{reference:?}"),
            }))
        }
    }
}
