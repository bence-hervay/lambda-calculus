//! Tests of a matrix held in a form as data: its term, and its product.

use lambda_reduce::{Fuel, ReadBackLimit};
use lambda_term::{TermId, TermStore};

use super::product::DISPATCH;
use super::{FormTag, TaggedRows};
use crate::StandardLibrary;
use crate::components::integer::accumulator::{FormedMatrix, ProductForm};
use crate::encoding::list::write_list_of_terms;
use crate::encoding::{DecodeStep, Encoding, Found};
use crate::library::Library;
use crate::number::Integer;
use crate::reference::Specified;
use crate::typed::{Boolean, List, LookupRow, Pair, Signed};

fn integers(values: &[i64]) -> Vec<Integer> {
    values.iter().map(|&value| Integer::from(value)).collect()
}

fn rows(values: &[&[i64]]) -> Vec<Vec<Integer>> {
    values.iter().map(|row| integers(row)).collect()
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
    let cases: [&[&[i64]]; 3] = [&[&[1, -2, 0], &[3, 2_047, -2_047]], &[&[100_000, 0, -1]], &[]];
    for form in ProductForm::ALL {
        for weights in cases {
            let Ok(matrix) = FormedMatrix::new(form, rows(weights)) else {
                assert_eq!(form, ProductForm::Lookup, "only the lookup form has a maximum");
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
    let vector = integers(&[700, -1_023, 5, 0, 300]);
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let tagged = library.lookup("integer_matrix_apply_formed").expect("defined");
    for form in ProductForm::ALL {
        let whole = library.lookup(form.product()).expect("defined");
        for rows in [&matrix[..3], &matrix[..], &wide[..]] {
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
