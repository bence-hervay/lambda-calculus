//! A row of a matrix held in a form, passed with a definition applied to
//! it and built over the weights' terms its store holds.

use lambda_reduce::SessionError;
use lambda_term::{TermId, TermStore};

use super::encoding::{FormTag, PAIR, TaggedRow};
use crate::components::integer::accumulator::WeightRow;
use crate::encoding::Encoding;
use crate::evaluation::{
    AppliedValue, Applying, Argument, ArgumentVisitor, Entered, Entering, Letters,
};
use crate::library::Library;

/// A [`TaggedRow`], a row of a matrix held in a form, with a definition of
/// the library applied to it, named at run time by the [`AppliedValue`]:
/// `integer_matrix_row_formed`, which makes the row its form's. It is
/// passed and held as [`AppliedBy`](crate::evaluation::AppliedBy) passes
/// and holds a value, and its term is the same; but the term is built over
/// the terms of the weights its store already holds, each found by a
/// lookup, so that every row after the first adds to a store, and costs
/// to build, about a node a weight. The native definition receives the
/// row.
pub struct AppliedRow;

impl Argument for AppliedRow {
    type Passed<'a> = AppliedValue<'a, WeightRow>;

    fn definitions(passed: &Self::Passed<'_>, each: &mut impl FnMut(&'static str)) {
        each(passed.definition());
    }

    fn encode(passed: &Self::Passed<'_>, library: &mut Library) -> TermId {
        let name = passed.definition();
        let definition = library
            .lookup(name)
            .unwrap_or_else(|| panic!("the library has no definition of `{name}`"));
        let value = passed.shared();
        passed.cell().term_built_by::<Self>(library.store_mut(), |store| {
            let row = value.term::<TaggedRow>(store);
            store.app(definition, row)
        })
    }

    fn enter(
        passed: &Self::Passed<'_>,
        entering: &mut Entering<'_>,
    ) -> Result<Entered, SessionError> {
        let value = passed.shared();
        let holding = Applying { value: value.holding(), applied: value.holding() };
        entering.applied_over(
            passed.definition(),
            passed.cell(),
            value.cell(),
            holding,
            |store, letters| {
                value.cell().term_built_by::<TaggedRow>(store, |store| {
                    tagged_over(value.value(), store, letters)
                })
            },
        )
    }

    fn visit(passed: &Self::Passed<'_>, visitor: &mut impl ArgumentVisitor) {
        visitor.applied::<TaggedRow>(passed.definition(), &passed.shared());
    }
}

/// The [`TaggedRow`] of `row` in `store`, its weights' terms found in
/// `letters`: the same term as [`TaggedRow::encode`] builds.
fn tagged_over(row: &WeightRow, store: &mut TermStore, letters: &mut Letters) -> TermId {
    let tag = <FormTag as Encoding>::encode(&row.form(), store).term();
    let weights = row.encode_over(store, letters).term();
    PAIR.construct(0, &[tag, weights], store)
}
