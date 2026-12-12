//! Checking a store against what it is meant to hold.

use lambda_reduce::Fuel;
use lambda_syntax::{TextLimit, named};
use lambda_term::Depth;

use super::{Store, StoreLayout};
use crate::encoding::Encoding;
use crate::library::{EvaluateError, Library};
use crate::reference::{
    CheckOptions, Checkable, Disagreement, DisagreementKind, Specified, TermForm,
};

impl<A: Encoding, L: StoreLayout> Checkable for Store<A, L> {
    /// A store is evaluated and compared with the store its layout makes
    /// from the encodings of the values it is meant to hold: both are in
    /// normal form, and a normal form is unique, so they are the same term
    /// exactly when the store holds those values.
    fn check_with(
        specified: &Specified<Self>,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<usize, Disagreement> {
        let term = specified.term().term();
        let disagreement = |kind| Disagreement { component: None, term, kind };
        let reference = specified
            .reference()
            .map_err(|overflow| disagreement(DisagreementKind::ReferenceOverflow(overflow)))?;
        let evaluated = match options.form {
            TermForm::Spliced => term,
            TermForm::Linked => {
                let free_depth = library.store().free_depth(term);
                if free_depth != Depth::ZERO {
                    return Err(disagreement(DisagreementKind::NotClosed { free_depth }));
                }
                library.link(term).term
            }
        };
        let normal_form = library.normalize(evaluated, fuel).map_err(|error| {
            disagreement(DisagreementKind::NoValue(Box::new(EvaluateError::Normalize(error))))
        })?;
        let store = library.store_mut();
        let values: Vec<_> =
            reference.values().iter().map(|value| A::encode(value, store).term()).collect();
        let expected = reference
            .layout()
            .construct_terms(&values, store)
            .expect("a store value has one value for every variable");
        if normal_form.term == expected {
            return Ok(1);
        }
        let limit = TextLimit::bytes(400);
        Err(disagreement(DisagreementKind::Different {
            computed: named::bounded(library.store(), normal_form.term, limit).to_string(),
            reference: format!("{:?}", reference.values()),
        }))
    }
}
