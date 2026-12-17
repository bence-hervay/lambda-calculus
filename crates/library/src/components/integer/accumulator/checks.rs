//! What the accumulator's components are checked on: the vectors, the
//! matrices, the integers and weights, and the check of a form of the
//! product, its row and its preparation.

use lambda_reduce::Fuel;
use lambda_term::{Index, TermStore};

use super::Preparation;
use super::components::dot_product;
use crate::encoding::accumulator::write_digits;
use crate::encoding::lookup::maximum_weight;
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::reference::native::binary;
use crate::reference::{
    CheckOptions, Checkable, Disagreement, Sampled, Specified, Supply, check_supplied,
};
use crate::typed::{Accumulator, Function2, List, LookupRow, Signed, TermType, TernaryRow, Typed};

/// Checks the pieces of a form of the product: the row on vectors
/// prepared for it, and the preparation through the row, `λr v. row r
/// (prepare v)` on every pair of samples. The two counts of evaluations
/// come back in that order: the preparation's, then the row's.
pub(super) fn check_form<R, V>(
    preparation: Specified<Preparation<V>>,
    row: Specified<Function2<R, V, Signed>>,
    library: &mut Library,
    fuel: Fuel,
    options: CheckOptions,
) -> (Result<usize, Disagreement>, Result<usize, Disagreement>)
where
    R: Sampled + TermType<Value = Vec<Integer>>,
    V: TermType<Value = Vec<Integer>>,
{
    let through = {
        let store = library.store_mut();
        let r = store.var(Index::new(1));
        let v = store.var(Index::ZERO);
        let prepared = store.app(preparation.term().term(), v);
        let applied = store.app(row.term().term(), r);
        let body = store.app(applied, prepared);
        let inner = store.abs(body);
        let term = store.abs(inner);
        let composed: Specified<Function2<R, List<Signed>, Signed>> = Specified::new(
            Typed::assume(term),
            binary(|row: Vec<Integer>, vector: Vec<Integer>| dot_product(&row, &vector)),
        );
        Checkable::check_with(&composed, library, fuel, options)
    };
    let supplied = move |library: &mut Library| -> Supply<(Specified<R>, Specified<V>)> {
        let store = library.store_mut();
        let rows = R::samples(store);
        let mut supplied = Vec::new();
        for vector in sample_vectors() {
            let prepared = preparation.apply_to(vector, store);
            for row in &rows {
                supplied.push((row.clone(), prepared.clone()));
            }
        }
        Ok(supplied)
    };
    let on_prepared = check_supplied(&row, supplied, library, fuel, options);
    (through, on_prepared)
}

/// The vectors the rows of every form are checked on, prepared: none,
/// shorter than most rows, and longer, with small, wide and negative
/// entries.
pub(super) fn sample_vectors() -> Vec<Vec<Integer>> {
    let vector = |entries: &[i64]| entries.iter().map(|&x| Integer::from(x)).collect::<Vec<_>>();
    vec![
        vector(&[]),
        vector(&[3, -2, 0]),
        vector(&[1, 0, -1, 5, -7, 2, 0, 9]),
        vector(&[
            1000, -70_000, 65_537, 2, -3, 0, 4, 5, -6, 7, 8, -9, 10, 11, 12, -13, 14, 15, 16, 17,
            -18,
        ]),
    ]
}

/// The integers that prepared ones are made of in the checks: the samples,
/// and some that are longer than an accumulator's samples.
pub(super) fn prepared_values() -> Vec<Integer> {
    [0, 1, -1, 2, -3, 6, -8, 11, 255, -256, 65_537].map(Integer::from).into()
}

/// The weights `accumulator_weight` is checked with: every digit below
/// sixteen, each level of four bits, and the digits read past sixteen bits.
pub(super) fn weight_values() -> Vec<Integer> {
    [0, 1, -1, 2, 3, -5, 15, 16, -17, 255, 256, -1000, 65_535, 65_536, -70_000]
        .map(Integer::from)
        .into()
}

/// The matrices the products are checked on: none, few rows, and many
/// rows with rows of every kind: zero, one weight, small weights, weights
/// of every level, negative ones, and a row that is longer than most
/// vectors.
pub(super) fn sample_matrices() -> Vec<Vec<Vec<Integer>>> {
    let row = |weights: &[i64]| weights.iter().map(|&w| Integer::from(w)).collect::<Vec<_>>();
    let few = vec![row(&[1, -2, 0, 3]), row(&[0, 0, 7]), row(&[-300, 17, 0, 1, 2])];
    let many = vec![
        row(&[0, 0, 0]),
        row(&[0, 5]),
        row(&[1, -1, 0, 1, -1, 1]),
        row(&[3, 7, -15, 2, 0, 9]),
        row(&[16, -255, 100, 4]),
        row(&[256, -4097, 65_535, 1]),
        row(&[65_536, -1, -70_000, 2]),
        row(&[2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]),
        row(&[]),
    ];
    // Twelve bits and less, for the rows of lookups: every split of a
    // weight into two signed digits of six bits, the top ones included.
    let lookups = vec![
        row(&[4095, -4095, 4064, -4063, 2080, -2081, 64, -64]),
        row(&[31, -32, 32, 33, -33, 63, 0, 1]),
        row(&[4000, 0, -1, 2047, -2048, 100, 0, 7]),
    ];
    // Fourteen bits and the widest of eighteen, for the wide rows of
    // lookups: a third digit of every sign, alone and with the others.
    let wide = vec![
        row(&[8191, -8191, 4096, -4096, 2016, -2017, 133_120, -133_121]),
        row(&[262_143, -262_143, 0, 6000, -7000, 1, 4095, -64]),
    ];
    // Ternary weights, for the rows of ternary blocks: every pattern of a
    // block of two, rows that fill their last block of four or of five and
    // rows that leave it short, and a row longer than most vectors.
    let ternary = vec![
        row(&[1, -1, 0, 1, -1, -1, 0, 0, 1, 1]),
        row(&[0, 0, 0, 0, -1, 0, 1, 0]),
        row(&[-1, 1, 1, -1, 0]),
        row(&[1]),
        row(&[0, -1, 0, 1, 1, 0, -1, -1, 1, 0, 0, 1, -1, 1, 0, 1, -1, 0, 0, -1, 1]),
    ];
    vec![Vec::new(), few, many, lookups, wide, ternary]
}

impl<const K: usize> Sampled for TernaryRow<K> {
    /// The rows the products are checked on whose weights are all −1, 0
    /// or 1.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let held =
            |row: &Vec<Integer>| row.iter().all(|weight| weight.magnitude() <= Natural::one());
        sample_matrices()
            .into_iter()
            .flatten()
            .filter(held)
            .map(|row| Specified::value(row, store))
            .collect()
    }
}

impl<const D: usize, const N: usize> Sampled for LookupRow<D, N> {
    /// The rows the products are checked on whose weights the row holds,
    /// and a row of the widest weights it holds, of both signs.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let maximum = Integer::from(maximum_weight::<D, N>());
        let held =
            |row: &Vec<Integer>| row.iter().all(|weight| weight.magnitude() <= maximum.magnitude());
        let widest =
            vec![maximum.clone(), -&maximum, Integer::from(1), -&maximum + Integer::from(1)];
        sample_matrices()
            .into_iter()
            .flatten()
            .filter(held)
            .chain([widest])
            .map(|row| Specified::value(row, store))
            .collect()
    }
}

impl Sampled for Accumulator {
    /// The samples of integers, each with the fewest digits, and some
    /// integers with digits to spare: zeros above a positive one, threes
    /// above a negative one.
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        let canonical =
            [0, 1, -1, 2, -3, 6, -8, 11].map(|value| Specified::value(Integer::from(value), store));
        let spare =
            [(&[0, 0, 0][..], false, 0), (&[3, 3][..], true, -1), (&[1, 1, 0][..], false, 5)].map(
                |(digits, negative, value)| {
                    Specified::new(
                        Typed::assume(write_digits(digits, negative, store)),
                        Integer::from(value),
                    )
                },
            );
        canonical.into_iter().chain(spare).collect()
    }
}
