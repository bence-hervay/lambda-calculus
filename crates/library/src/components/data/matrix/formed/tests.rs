//! Tests of a matrix held in a form as data: its term, and its product.

use std::cmp::Ordering;

use lambda_reduce::{Fuel, ReadBackLimit};
use lambda_term::{TermId, TermStore};

use super::product::{DISPATCH, ROW_DISPATCH};
use super::{FormTag, TaggedRow, TaggedRows, apply_by_rows};
use crate::StandardLibrary;
use crate::components::integer::accumulator::{FormedMatrix, ProductForm, WeightRow};
use crate::encoding::list::write_list_of_terms;
use crate::encoding::{DecodeStep, Encoding, Found};
use crate::evaluation::{
    Application, Component, ComponentIdentity, Evaluator, Held, HeldName, Letters, Lifetime,
    Observer, Output, Passed, Passing, Rows, Stage, Staged,
};
use crate::library::Library;
use crate::number::Integer;
use crate::reference::Specified;
use crate::typed::{Boolean, List, LookupRow, Pair, Signed, TernaryRow};

fn integers(values: &[i64]) -> Vec<Integer> {
    values.iter().map(|&value| Integer::from(value)).collect()
}

fn rows(values: &[&[i64]]) -> Vec<Vec<Integer>> {
    values.iter().map(|row| integers(row)).collect()
}

/// `weights`, each cut down to the widest the form holds with its sign
/// kept: the ternary form's are their signs.
fn held_by(form: ProductForm, weights: &[Vec<Integer>]) -> Vec<Vec<Integer>> {
    let Some(maximum) = form.maximum_weight() else { return weights.to_vec() };
    let maximum = Integer::from(maximum);
    let cut = |weight: &Integer| weight.clone().clamp(-maximum.clone(), maximum.clone());
    weights.iter().map(|row| row.iter().map(cut).collect()).collect()
}

#[test]
fn every_form_is_a_tag_of_its_own() {
    let mut store = TermStore::new();
    let tags: Vec<TermId> =
        ProductForm::ALL.iter().map(|form| FormTag::encode(form, &mut store).term()).collect();
    for (form, &tag) in ProductForm::ALL.iter().zip(&tags) {
        assert_eq!(FormTag::decode(&store, tag), Ok(*form));
    }
    let distinct: std::collections::HashSet<_> = tags.iter().collect();
    assert_eq!(distinct.len(), ProductForm::ALL.len());
}

#[test]
fn a_matrix_in_every_form_is_the_pair_of_its_tag_and_its_rows() {
    let mut store = TermStore::new();
    let cases: [&[&[i64]]; 5] = [
        &[&[1, -2, 0], &[3, 2_047, -2_047]],
        &[&[8_191, -6_000, 0], &[4_096, 1, -4_097]],
        &[&[1_000_000, 0, -1]],
        &[&[1, -1, 0, 0, -1], &[0, 1]],
        &[],
    ];
    for form in ProductForm::ALL {
        for weights in cases {
            let Ok(matrix) = FormedMatrix::new(form, rows(weights)) else {
                assert!(form.maximum_weight().is_some(), "{form} holds every weight");
                continue;
            };
            let term = TaggedRows::encode(&matrix, &mut store).term();
            assert_eq!(TaggedRows::decode(&store, term), Ok(matrix.clone()));
            let value = (form, rows(weights));
            let pair = match form {
                ProductForm::Plain
                | ProductForm::Rows
                | ProductForm::Tabled
                | ProductForm::Digits
                | ProductForm::Multipliers => {
                    <Pair<FormTag, List<List<Signed>>>>::encode(&value, &mut store).term()
                }
                ProductForm::Lookup => {
                    <Pair<FormTag, List<LookupRow<3, 2>>>>::encode(&value, &mut store).term()
                }
                ProductForm::LookupWide => {
                    <Pair<FormTag, List<LookupRow<3, 3>>>>::encode(&value, &mut store).term()
                }
                ProductForm::Ternary => {
                    <Pair<FormTag, List<TernaryRow<4>>>>::encode(&value, &mut store).term()
                }
            };
            assert_eq!(term, pair, "{form}");
        }
    }
}

#[test]
fn a_term_that_is_no_matrix_in_a_form_is_refused_where_it_fails() {
    let mut store = TermStore::new();
    // A tag of the wrong number of forms.
    let wrong = <Pair<Boolean, List<List<Signed>>>>::encode(&(true, rows(&[&[1]])), &mut store);
    let error = TaggedRows::decode(&store, wrong.term()).unwrap_err();
    assert_eq!(error.path, [DecodeStep::First]);
    let forms = u32::try_from(ProductForm::ALL.len()).unwrap();
    assert_eq!(error.found, Found::Binders { expected: forms, found: 2 });
    // A row that is an integer, not a list of them.
    let wrong = <Pair<FormTag, List<Signed>>>::encode(
        &(ProductForm::Rows, vec![Integer::from(5)]),
        &mut store,
    );
    let error = TaggedRows::decode(&store, wrong.term()).unwrap_err();
    assert_eq!(error.path, [DecodeStep::Second, DecodeStep::Element(0)]);
    assert_eq!(error.found, Found::Binders { expected: 2, found: 3 });
    // No pair at all.
    let integer = Signed::encode(&Integer::from(5), &mut store).term();
    let error = TaggedRows::decode(&store, integer).unwrap_err();
    assert!(error.path.is_empty());
    assert_eq!(error.found, Found::Binders { expected: 1, found: 3 });
}

/// The beta-steps and the normal form of `function m v`, reduced by the
/// machine.
fn reduced(
    library: &mut Library,
    function: TermId,
    matrix: TermId,
    vector: &[Integer],
) -> (u64, Vec<Integer>) {
    let store = library.store_mut();
    let vector = Specified::<List<Signed>>::value(vector.to_vec(), store).term().term();
    let applied = store.app(function, matrix);
    let applied = store.app(applied, vector);
    let reduction =
        lambda_reduce::normalize(store, applied, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED)
            .unwrap();
    let normal = reduction.finished().expect("a product finishes");
    (reduction.metrics.beta_steps, <List<Signed>>::decode(store, normal).unwrap())
}

#[test]
fn the_product_by_the_tag_is_the_form_s_own_with_the_choice_beyond_it() {
    // In every form, of a few rows and of more than the plain form is
    // chosen for, with a weight past sixteen bits: the normal form of the
    // form's whole product of the rows, in its beta-steps and those that
    // take the matrix apart, choose the form and make the pair.
    let matrix: Vec<Vec<Integer>> = (0..12_i64)
        .map(|r| {
            (0..5)
                .map(|c| {
                    let magnitude = (r * 5 + c) * 997 % 4_096;
                    Integer::from(if (r + c) % 3 == 0 { -magnitude } else { magnitude })
                })
                .collect()
        })
        .collect();
    let mut wide = matrix.clone();
    wide[3][1] = Integer::from(90_001);
    let trits: Vec<Vec<Integer>> = matrix
        .iter()
        .map(|row| {
            row.iter()
                .map(|weight| match weight.sign() {
                    Ordering::Less => Integer::from(-1),
                    Ordering::Equal => Integer::zero(),
                    Ordering::Greater => Integer::from(1),
                })
                .collect()
        })
        .collect();
    let vector = integers(&[700, -1_023, 5, 0, 300]);
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let tagged = library.lookup("integer_matrix_apply_formed").expect("defined");
    for form in ProductForm::ALL {
        let whole = library.lookup(form.product()).expect("defined");
        for rows in [&matrix[..3], &matrix[..], &wide[..], &trits[..]] {
            // A form holds weights up to its maximum only.
            let Ok(value) = FormedMatrix::new(form, rows.to_vec()) else { continue };
            let expected = value.product(&vector);
            let store = library.store_mut();
            let term = TaggedRows::encode(&value, store).term();
            let own_rows: Vec<TermId> =
                rows.iter().map(|row| form.encode_row(row, store).term()).collect();
            let plain = write_list_of_terms(&own_rows, store);
            let (by_tag, by_tag_normal) = reduced(&mut library, tagged, term, &vector);
            let (own, own_normal) = reduced(&mut library, whole, plain, &vector);
            assert_eq!(by_tag_normal, expected, "{form}");
            assert_eq!(own_normal, expected, "{form}");
            assert_eq!(by_tag, own + DISPATCH, "{form} at {} rows", rows.len());
        }
    }
}

#[test]
fn a_row_in_every_form_is_the_pair_of_its_tag_and_its_row() {
    // Kept in sixteen bits, in thirty-two or as integers, a row is the
    // pair of its tag and its row in the form's encoding, and reads back
    // as it was.
    let mut store = TermStore::new();
    let cases: [&[i64]; 5] =
        [&[1, -2, 0, 2_047], &[40_000, -1], &[1 << 40], &[1, -1, 0, 0, 1], &[]];
    for form in ProductForm::ALL {
        for case in cases {
            let Ok(matrix) = FormedMatrix::new(form, vec![integers(case)]) else {
                assert!(form.maximum_weight().is_some(), "{form} holds every weight");
                continue;
            };
            let row: &WeightRow = &matrix.row(0);
            assert_eq!((row.form(), row.integers(), row.len()), (form, integers(case), case.len()));
            let term = TaggedRow::encode(row, &mut store).term();
            assert_eq!(TaggedRow::decode(&store, term).as_ref(), Ok(row));
            let value = (form, integers(case));
            let pair = match form {
                ProductForm::Plain
                | ProductForm::Rows
                | ProductForm::Tabled
                | ProductForm::Digits
                | ProductForm::Multipliers => {
                    <Pair<FormTag, List<Signed>>>::encode(&value, &mut store).term()
                }
                ProductForm::Lookup => {
                    <Pair<FormTag, LookupRow<3, 2>>>::encode(&value, &mut store).term()
                }
                ProductForm::LookupWide => {
                    <Pair<FormTag, LookupRow<3, 3>>>::encode(&value, &mut store).term()
                }
                ProductForm::Ternary => {
                    <Pair<FormTag, TernaryRow<4>>>::encode(&value, &mut store).term()
                }
            };
            assert_eq!(term, pair, "{form}");
        }
    }
}

#[test]
fn a_row_in_its_form_that_is_no_row_is_refused_where_it_fails() {
    // A list under the lookup form's tag is no lookup row, refused at the
    // row; a term that is no pair, refused at once.
    let mut store = TermStore::new();
    let value = (ProductForm::Lookup, integers(&[1, 2]));
    let mismatched = <Pair<FormTag, List<Signed>>>::encode(&value, &mut store).term();
    let error = TaggedRow::decode(&store, mismatched).unwrap_err();
    assert_eq!(error.path.first(), Some(&DecodeStep::Second), "{error:?}");
    let integer = Signed::encode(&Integer::from(3), &mut store).term();
    assert!(TaggedRow::decode(&store, integer).unwrap_err().path.is_empty());
}

/// The beta-steps and the normal form of `integer_matrix_row_apply r p`,
/// `r` made of the row `row` and `p` the vector `vector` prepared by the
/// form, reduced by the machine.
fn row_applied(
    library: &mut Library,
    row: TermId,
    form: ProductForm,
    vector: &[Integer],
) -> (u64, Integer) {
    let apply = library.lookup("integer_matrix_row_apply").expect("defined");
    let preparation = library.lookup(form.preparation()).expect("defined");
    let store = library.store_mut();
    let vector = Specified::<List<Signed>>::value(vector.to_vec(), store).term().term();
    let prepared = store.app(preparation, vector);
    let applied = store.app(apply, row);
    let applied = store.app(applied, prepared);
    let reduction =
        lambda_reduce::normalize(store, applied, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED)
            .unwrap();
    let normal = reduction.finished().expect("a dot product finishes");
    (reduction.metrics.beta_steps, Signed::decode(store, normal).unwrap())
}

#[test]
fn a_row_made_by_the_tag_is_the_form_s_own_with_the_choice_beyond_it() {
    // In every form: the dot product of the row made by its tag with the
    // vector prepared by the form is the form's own row's, in its
    // beta-steps and those that take the row apart and choose the form.
    let weights = integers(&[700, -1_023, 5, 0, 2_047, -3]);
    let vector = integers(&[3, -4, 1_000, 7, -2, 90_000]);
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let by_tag = library.lookup("integer_matrix_row_formed").expect("defined");
    for form in ProductForm::ALL {
        let weights = held_by(form, std::slice::from_ref(&weights));
        let matrix = FormedMatrix::new(form, weights).expect("narrow weights");
        let row = matrix.row(0);
        let expected = row.dot(&vector);
        let own_row = library.lookup(form.row()).expect("defined");
        let store = library.store_mut();
        let tagged = TaggedRow::encode(&row, store).term();
        let made_by_tag = store.app(by_tag, tagged);
        let own = row.encode(store).term();
        let made = store.app(own_row, own);
        let (tag_steps, tag_sum) = row_applied(&mut library, made_by_tag, form, &vector);
        let (own_steps, own_sum) = row_applied(&mut library, made, form, &vector);
        assert_eq!((tag_sum, own_sum), (expected.clone(), expected), "{form}");
        assert_eq!(tag_steps, own_steps + ROW_DISPATCH, "{form}");
    }
}

/// The beta-steps and the row's passing of every application reduced.
#[derive(Default)]
struct Reduced(Vec<(u64, Passing)>);

impl Observer for Reduced {
    fn entered<C: Component>(&mut self, _: &Application, _: &Passed<'_, C>) {}

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        let reduction = application.reduction.expect("reduced");
        let passing = application.passings.and_then(|passings| passings.get(0)).expect("reduced");
        self.0.push((reduction.beta_steps, passing));
    }
}

/// Four steps of the product of `matrix`, held for `lifetime`, with a
/// vector and then three times another, a row at a time: the products,
/// and the beta-steps and the row's passing of every application.
fn by_rows(matrix: &FormedMatrix, lifetime: Lifetime) -> (Vec<Vec<Integer>>, Vec<(u64, Passing)>) {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let held = Held::with_lifetime(HeldName::new("m"), matrix.clone(), lifetime);
    let reduce = |_: &ComponentIdentity| Stage::Reduce;
    let mut staged =
        Staged::with_observer(&mut library, reduce, Reduced::default(), Fuel::UNLIMITED);
    let mut products = Vec::new();
    let (first, later) = (integers(&[3, -4, 1_000]), integers(&[-1, 0, 77]));
    for vector in [first, later.clone(), later.clone(), later] {
        products
            .push(apply_by_rows(&mut staged, &held, matrix.form(), &vector).expect("a product"));
        staged.finish_step();
    }
    (products, staged.into_observer().0)
}

#[test]
fn a_held_matrix_in_every_form_applied_a_row_at_a_time_is_its_product() {
    // In every form, held for the session or for each application: the
    // product, a row made by its tag applied to the vector prepared once.
    // Held for the session, a row is made once, and found made at the
    // later steps, where entered for each application it is made every
    // time. What the session's definitions force is forced by the time
    // the same vector comes a second time: the third and the fourth step
    // cost the same, and less held than entered.
    // Cut down to signs for the ternary form, the rows stay distinct, since
    // a row entered twice in a session is made already.
    let weights = rows(&[&[1, -2, 3], &[2_047, 0, -2_047], &[5, 5, 5], &[0, 0, 0]]);
    for form in ProductForm::ALL {
        let matrix = FormedMatrix::new(form, held_by(form, &weights)).expect("narrow weights");
        let (held, held_steps) = by_rows(&matrix, Lifetime::Session);
        let (entered, entered_steps) = by_rows(&matrix, Lifetime::Application);
        let later = matrix.product(&integers(&[-1, 0, 77]));
        let expected =
            vec![matrix.product(&integers(&[3, -4, 1_000])), later.clone(), later.clone(), later];
        assert_eq!((&held, &entered), (&expected, &expected), "{form}");
        let rows = weights.len();
        // Made at the first step and found at the later ones.
        let (first, later) = held_steps.split_at(rows);
        assert!(first.iter().all(|&(_, passing)| passing == Passing::Made), "{form}");
        assert!(later.iter().all(|&(_, passing)| passing == Passing::Root), "{form}");
        assert!(entered_steps.iter().all(|&(_, passing)| passing == Passing::Entered), "{form}");
        for row in 0..rows {
            let step = |steps: &[(u64, Passing)], step: usize| steps[step * rows + row].0;
            assert_eq!(step(&held_steps, 2), step(&held_steps, 3), "{form}: row {row}");
            assert_eq!(step(&entered_steps, 2), step(&entered_steps, 3), "{form}: row {row}");
            assert!(step(&held_steps, 2) < step(&entered_steps, 2), "{form}: row {row}");
        }
    }
}

#[test]
fn a_row_built_over_the_weights_its_store_holds_is_the_row_and_adds_its_spine() {
    // A row whose weights the store holds already, each found by value:
    // the row's own term, and no more nodes than its spine, n + 2 in the
    // lookup form and a cell a weight in the forms of lists. The ternary
    // form's spine, over the blocks its store holds, is counted with the
    // accumulator's tests.
    let weights = rows(&[&[7, -7, 300, 0, 2_047], &[300, 2_047, 7, -7, 0, 7]]);
    for form in ProductForm::ALL {
        if form == ProductForm::Ternary {
            continue;
        }
        let matrix = FormedMatrix::new(form, weights.clone()).expect("narrow weights");
        let (mut store, mut letters) = (TermStore::new(), Letters::default());
        let first = matrix.row(0).encode_over(&mut store, &mut letters).term();
        assert_eq!(first, matrix.row(0).encode(&mut store).term(), "{form}");
        assert_eq!(letters.len(), 5, "{form}");
        let before = store.len();
        let second = matrix.row(1).encode_over(&mut store, &mut letters).term();
        let added = store.len() - before;
        assert_eq!(letters.len(), 5, "{form}");
        assert_eq!(second, matrix.row(1).encode(&mut store).term(), "{form}");
        match form.maximum_weight() {
            Some(_) => assert_eq!(added, 6 + 2, "{form}"),
            None => assert!(added <= 4 * 6, "{form}: {added}"),
        }
    }
}
