//! What the product of a form costs whole and in pieces, and a held matrix made of its form's rows.

use super::*;

/// What the product of a form costs: reduced whole; as
/// `accumulator_apply` of the matrix held in the form; and in its pieces,
/// in a session of the machine, the vector prepared as one root, and every
/// row compiled as a root of its own, applied to it and normalised, one
/// after the other. Each row's result is checked against the native dot
/// product, and the held matrix's against the whole's.
struct Costs {
    whole: u64,
    held: u64,
    pieces: u64,
}

fn whole_and_pieces(
    library: &mut Library,
    form: ProductForm,
    matrix: &[Vec<Integer>],
    vector: &[Integer],
) -> Costs {
    let held =
        FormedMatrix::new(form, matrix.to_vec()).expect("the weights fit").term(library).term();
    let apply = library.lookup("accumulator_apply").expect("accumulator_apply is defined");
    let [product, preparation, row] = [form.product(), form.preparation(), form.row()]
        .map(|name| library.lookup(name).unwrap_or_else(|| panic!("{name} is defined")));
    let store = library.store_mut();
    let rows: Vec<TermId> = matrix.iter().map(|row| form.encode_row(row, store).term()).collect();
    let m = crate::encoding::list::write_list_of_terms(&rows, store);
    let v = Specified::<List<Signed>>::value(vector.to_vec(), store).term().term();
    let applied = store.app(product, m);
    let whole = store.app(applied, v);
    let reduced =
        lambda_reduce::normalize(store, whole, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED).unwrap();
    assert!(reduced.finished().is_some(), "{form} finishes whole");
    let applied = store.app(apply, held);
    let applied = store.app(applied, v);
    let by_held =
        lambda_reduce::normalize(store, applied, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED)
            .unwrap();
    assert_eq!(by_held.finished(), reduced.finished(), "{form} held computes the whole's product");
    let mut session = Session::new(MachineOptions::DEFAULT);
    let prepared = store.app(preparation, v);
    let prepared = session.enter(store, prepared).unwrap();
    let mut pieces = 0;
    for (weights_term, weights) in rows.into_iter().zip(matrix) {
        let compiled = store.app(row, weights_term);
        let compiled = session.enter(store, compiled).unwrap();
        let applied = session.apply(compiled, &[prepared]).unwrap();
        let run = session.normalize(applied, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED).unwrap();
        pieces += run.metrics.beta_steps;
        let normal_form = session.read(applied, store).unwrap().expect("normalised");
        let expected: Integer = weights.iter().zip(vector).map(|(w, x)| w * x).sum();
        assert_eq!(Signed::decode(store, normal_form).unwrap(), expected, "{form}");
    }
    Costs { whole: reduced.metrics.beta_steps, held: by_held.metrics.beta_steps, pieces }
}

#[test]
fn the_pieces_of_every_form_and_its_held_matrix_cost_what_the_whole_costs() {
    // A matrix as a model's: twelve-bit weights, a third of them negative,
    // and rows of a single weight, which multiply integers, with a vector
    // of activations of ten bits and a zero. Whole, the product takes the
    // steps of its pieces and those of the two maps over the rows and of
    // applying each row to the prepared vector, the same in every form; the
    // matrix held in the form, its rows made, takes the steps of the whole
    // less those of mapping the form's row over the matrix.
    let matrix: Vec<Vec<Integer>> = (0..48_i64)
        .map(|r| {
            (0..6)
                .map(|c| {
                    let magnitude = (r * 6 + c) * 997 % 4096;
                    let weight = if (r + c) % 3 == 0 { -magnitude } else { magnitude };
                    Integer::from(if r % 16 == 5 && c > 0 { 0 } else { weight })
                })
                .collect()
        })
        .collect();
    // And a matrix of ternary weights, which every form holds: no two rows
    // alike, since a row entered again is made already in a session.
    let trits: Vec<Vec<Integer>> = (0..48_i64)
        .map(|r| (0..6).map(|c| Integer::from((r * 13 + 5) / 3_i64.pow(c) % 3 - 1)).collect())
        .collect();
    let vector: Vec<Integer> = [700, -1023, 5, 0, 300, -64].map(Integer::from).into();
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    for form in ProductForm::ALL {
        for weights in [&matrix, &trits] {
            if FormedMatrix::new(form, weights.clone()).is_err() {
                continue;
            }
            for rows in [16, 48] {
                let Costs { whole, held, pieces } =
                    whole_and_pieces(&mut library, form, &weights[..rows], &vector);
                let rows = rows as u64;
                assert_eq!(whole, pieces + GLUE_A_ROW * rows + GLUE, "{form} at {rows} rows");
                assert_eq!(
                    whole,
                    held + MAKING_A_ROW * rows + MAKING,
                    "{form} held at {rows} rows"
                );
            }
        }
    }
}

/// The beta-steps of the two maps and the application of a row to the
/// prepared vector, a row.
const GLUE_A_ROW: u64 = 19;

/// The beta-steps that bind the matrix and the vector, and end the maps.
const GLUE: u64 = 15;

/// The beta-steps of mapping a form's row over the matrix, a row, that a
/// matrix held in the form has taken already.
const MAKING_A_ROW: u64 = 8;

/// The beta-steps of binding the matrix and ending that map, less those of
/// taking the held matrix apart.
const MAKING: u64 = 2;

#[test]
fn a_held_matrix_is_its_form_s_preparation_and_its_rows_made_by_the_form() {
    // The term of a row passed alone, the form's row applied to the row in
    // the form's encoding, is the very subterm of the held matrix's term, in
    // every form; and that encoding is the list of the weights in every form
    // that compiles its rows, their paths in the lookup form and their
    // blocks in the ternary form, each read back by the form.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    for form in ProductForm::ALL {
        for rows in sample_matrices() {
            let Ok(matrix) = FormedMatrix::new(form, rows) else {
                assert!(form.maximum_weight().is_some(), "{form} holds every weight");
                continue;
            };
            let held = matrix.term(&mut library).term();
            for row in matrix.rows() {
                let weights = &row.integers();
                let encoded = form.encode_row(weights, library.store_mut()).term();
                let store = library.store_mut();
                let expected = match form {
                    ProductForm::Plain
                    | ProductForm::Rows
                    | ProductForm::Tabled
                    | ProductForm::Digits
                    | ProductForm::Multipliers => <List<Signed>>::encode(weights, store).term(),
                    ProductForm::Lookup => <LookupRow<3, 2>>::encode(weights, store).term(),
                    ProductForm::LookupWide => <LookupRow<3, 3>>::encode(weights, store).term(),
                    ProductForm::Ternary => <TernaryRow<4>>::encode(weights, store).term(),
                };
                assert_eq!(encoded, expected, "{form}");
                assert_eq!(row.encode(library.store_mut()).term(), encoded, "{form}");
                assert_eq!(
                    form.decode_row(library.store(), encoded).as_ref(),
                    Ok(weights),
                    "{form}"
                );
            }
            let made: Vec<TermId> = matrix
                .rows()
                .iter()
                .map(|row| {
                    let weights = form.encode_row(&row.integers(), library.store_mut());
                    form.make_row(weights, &mut library).term()
                })
                .collect();
            let preparation = library.lookup(form.preparation()).expect("the form is defined");
            let store = library.store_mut();
            let made = crate::encoding::list::write_list_of_terms(&made, store);
            let pair =
                crate::encoding::pair::CONSTRUCTORS.construct(0, &[preparation, made], store);
            assert_eq!(held, pair, "{form}");
        }
    }
}

#[test]
#[should_panic(expected = "the library has no definition of `accumulator_digit_row`")]
fn making_a_row_in_a_library_without_its_form_s_row_panics() {
    let mut library = Library::new();
    let weights = ProductForm::Digits.encode_row(&[Integer::from(3)], library.store_mut());
    let _ = ProductForm::Digits.make_row(weights, &mut library);
}
