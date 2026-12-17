//! What the group's components are checked on: small matrices, vectors,
//! tables and streams, and the arguments each component is checked with.

use super::{
    Fraction, FractionNumeral, GateTable, Gates, Multiplier, Places, PlacesNumeral, PowerTable,
    Powers, RescaledRows, WeightMatrix,
};
use crate::library::Library;
use crate::number::{Integer, Natural, integers};
use crate::reference::{Specified, Supply};
use crate::typed::number::Binary;
use crate::typed::{List, Pair, Signed};

/// A matrix of `rows` with the multipliers `(m, s)`.
pub(super) fn matrix(rows: &[&[i64]], multipliers: &[(u64, u64)]) -> WeightMatrix {
    let rows = rows.iter().map(|row| integers(row)).collect();
    let multipliers = multipliers
        .iter()
        .map(|&(multiplier, shift)| Multiplier { multiplier: Natural::from(multiplier), shift })
        .collect();
    WeightMatrix::new(rows, multipliers).expect("rows of one length, a multiplier each")
}

/// Matrices with vectors as long as their rows: a single entry, rows that
/// round both ways, a row of zeros, and more rows than the accumulator
/// multiplies integers for.
pub(super) fn matrices_and_vectors(
    library: &mut Library,
) -> Supply<(Specified<RescaledRows>, Specified<List<Signed>>)> {
    let tall: Vec<Vec<i64>> = (0..9).map(|row| vec![row - 4, 7 - 2 * row]).collect();
    let tall: Vec<&[i64]> = tall.iter().map(Vec::as_slice).collect();
    let cases = [
        (matrix(&[&[3]], &[(5, 1)]), vec![integers(&[-7]), integers(&[0])]),
        (
            matrix(&[&[1, 2, -3], &[0, 0, 0], &[-4, 5, 6]], &[(3, 1), (0, 0), (181, 7)]),
            vec![integers(&[5, -6, 7]), integers(&[1, 1, 1])],
        ),
        (
            matrix(
                &tall,
                &[(1, 0), (3, 2), (5, 1), (7, 3), (1, 1), (2, 0), (9, 4), (1, 0), (3, 1)],
            ),
            vec![integers(&[13, -11])],
        ),
    ];
    let store = library.store_mut();
    let mut supplied = Vec::new();
    for (matrix, vectors) in cases {
        let matrix = Specified::value(matrix, store);
        for vector in vectors {
            supplied.push((matrix.clone(), Specified::value(vector, store)));
        }
    }
    Ok(supplied)
}

/// No ε and a little, reciprocals of several widths, and shifts both ways.
pub(super) fn normalisations(
    library: &mut Library,
) -> Supply<(Specified<Binary>, Specified<FractionNumeral>, Specified<PlacesNumeral>)> {
    let store = library.store_mut();
    Ok([(0, 10, 10), (11, 6, 2), (3, 4, -1)]
        .map(|(epsilon, fraction, places)| {
            (
                Specified::value(Natural::from(epsilon), store),
                Specified::value(Fraction(fraction), store),
                Specified::value(Places(places), store),
            )
        })
        .into())
}

/// The arguments of a rotation: the fraction, the row of angles and the
/// vector.
pub(super) type Rotation =
    (Specified<FractionNumeral>, Specified<List<Pair<Signed, Signed>>>, Specified<List<Signed>>);

/// Rows of one and of two angles, on one head and on two.
pub(super) fn rotations(library: &mut Library) -> Supply<Rotation> {
    let angles = |pairs: &[(i64, i64)]| -> Vec<(Integer, Integer)> {
        pairs.iter().map(|&(c, s)| (Integer::from(c), Integer::from(s))).collect()
    };
    let cases = [
        (0, angles(&[(1, 0)]), integers(&[5, -3])),
        (3, angles(&[(6, -5)]), integers(&[5, -3, 7, 1])),
        (4, angles(&[(16, 0), (-9, 13)]), integers(&[-2, 9, 4, 4, 1, -1, 0, 3])),
    ];
    let store = library.store_mut();
    Ok(cases
        .into_iter()
        .map(|(fraction, row, x)| {
            (
                Specified::value(Fraction(fraction), store),
                Specified::value(row, store),
                Specified::value(x, store),
            )
        })
        .collect())
}

/// The arguments of an attention: the constants, then a query with its
/// keys and values.
pub(super) type Attention = (
    Specified<PlacesNumeral>,
    Specified<Powers>,
    Specified<FractionNumeral>,
    Specified<PlacesNumeral>,
    Specified<List<Signed>>,
    Specified<List<List<Signed>>>,
    Specified<List<List<Signed>>>,
);

/// One position, positions of equal scores, scores past the table, and
/// shifts both ways.
pub(super) fn attentions(library: &mut Library) -> Supply<Attention> {
    let rows =
        |rows: &[&[i64]]| -> Vec<Vec<Integer>> { rows.iter().map(|row| integers(row)).collect() };
    let small = PowerTable::new(Fraction(1), Fraction(3));
    let coarse = PowerTable::new(Fraction(0), Fraction(2));
    let cases = [
        (0, small.clone(), 5, 2, integers(&[1, 2]), rows(&[&[3, -1]]), rows(&[&[7, -9]])),
        (
            1,
            small.clone(),
            6,
            3,
            integers(&[2, -1]),
            rows(&[&[1, 1], &[1, 1], &[-3, 2]]),
            rows(&[&[10, 0], &[-5, 3], &[100, 100]]),
        ),
        (-1, coarse, 4, -1, integers(&[3]), rows(&[&[4], &[-4], &[1]]), rows(&[&[1], &[2], &[3]])),
        (2, small, 7, 0, integers(&[0, 0]), rows(&[&[5, 5], &[6, 6]]), rows(&[&[-1, 1], &[2, -2]])),
    ];
    let store = library.store_mut();
    Ok(cases
        .into_iter()
        .map(|(exponent, powers, fraction, attended, query, keys, values)| {
            (
                Specified::value(Places(exponent), store),
                Specified::value(powers, store),
                Specified::value(Fraction(fraction), store),
                Specified::value(Places(attended), store),
                Specified::value(query, store),
                Specified::value(keys, store),
                Specified::value(values, store),
            )
        })
        .collect())
}

/// The arguments of a gated unit: the table, the places, the gates and
/// the up projections.
pub(super) type Gating =
    (Specified<Gates>, Specified<PlacesNumeral>, Specified<List<Signed>>, Specified<List<Signed>>);

/// Gates below the table, inside it and above it, with up projections of
/// both signs.
pub(super) fn gates_and_units(library: &mut Library) -> Supply<Gating> {
    let gate = integers(&[-40, -33, -32, -3, 0, 5, 31, 32, 50]);
    let up = integers(&[3, -3, 7, 11, -5, 2, -1, 4, 6]);
    let store = library.store_mut();
    let cases = [(1, 1), (0, -2)];
    Ok(cases
        .map(|(fraction, places)| {
            (
                Specified::value(GateTable::new(Fraction(fraction)), store),
                Specified::value(Places(places), store),
                Specified::value(gate.clone(), store),
                Specified::value(up.clone(), store),
            )
        })
        .into())
}

/// Two vectors of one length.
pub(super) type TwoVectors = (Specified<List<Signed>>, Specified<List<Signed>>);

/// Streams with additions as wide as they are.
pub(super) fn streams(library: &mut Library) -> Supply<TwoVectors> {
    let store = library.store_mut();
    let cases =
        [(vec![], vec![]), (vec![3], vec![-5]), (vec![1, -2, 1 << 40], vec![-1, 7, 1 << 40])];
    Ok(cases
        .map(|(stream, added)| {
            (Specified::value(integers(&stream), store), Specified::value(integers(&added), store))
        })
        .into())
}

/// Logits with a single greatest, with ties for the greatest, and of one
/// token.
pub(super) fn logits(library: &mut Library) -> Supply<(Specified<List<Signed>>,)> {
    let store = library.store_mut();
    let cases: [&[i64]; 4] = [&[4], &[1, 5, 5, 2], &[-3, -1, -2], &[0, 7, -7, 7]];
    Ok(cases.map(|logits| (Specified::value(integers(logits), store),)).into())
}

/// The places and the two vectors of a squared rectifier's unit.
pub(super) type Rectified =
    (Specified<PlacesNumeral>, Specified<List<Signed>>, Specified<List<Signed>>);

/// Gates of both signs and of none, with shifts both ways.
pub(super) fn rectified_units(library: &mut Library) -> Supply<Rectified> {
    let gate = integers(&[-40, -1, 0, 1, 3, 17, 255]);
    let up = integers(&[3, -3, 7, 11, -5, 2, -1]);
    let store = library.store_mut();
    Ok([3, 0, -2]
        .map(|places| {
            (
                Specified::value(Places(places), store),
                Specified::value(gate.clone(), store),
                Specified::value(up.clone(), store),
            )
        })
        .into())
}

/// Divisors of zero, of one, odd and even, at fractions of none and of
/// several bits, with halves that round up.
pub(super) fn divisors(
    library: &mut Library,
) -> Supply<(Specified<FractionNumeral>, Specified<Binary>)> {
    let store = library.store_mut();
    let cases = [(0, 0), (0, 1), (3, 2), (3, 3), (10, 7), (10, 1_000), (1, 5)];
    Ok(cases
        .map(|(fraction, divisor)| {
            (
                Specified::value(Fraction(fraction), store),
                Specified::value(Natural::from(divisor), store),
            )
        })
        .into())
}

/// The arguments of a power: the places, the table, the greatest score
/// and a score.
pub(super) type Distance =
    (Specified<PlacesNumeral>, Specified<Powers>, Specified<Signed>, Specified<Signed>);

/// Scores at the greatest, a little below it, and past the table, at
/// places both ways.
pub(super) fn distances(library: &mut Library) -> Supply<Distance> {
    let small = PowerTable::new(Fraction(1), Fraction(3));
    let cases = [(0, 5, 5), (0, 5, 4), (1, 9, 2), (-1, 3, 1), (2, 40, -40)];
    let store = library.store_mut();
    Ok(cases
        .map(|(places, greatest, score)| {
            (
                Specified::value(Places(places), store),
                Specified::value(small.clone(), store),
                Specified::value(Integer::from(greatest), store),
                Specified::value(Integer::from(score), store),
            )
        })
        .into())
}

/// The arguments of a gate's unit: the table, the places, a gate and an
/// up projection.
pub(super) type GateEntry =
    (Specified<Gates>, Specified<PlacesNumeral>, Specified<Signed>, Specified<Signed>);

/// Gates below the table, at its ends, inside it and above it.
pub(super) fn gate_entries(library: &mut Library) -> Supply<GateEntry> {
    let cases = [(1, 1, -40, 3), (1, 1, -32, 7), (0, -2, -3, 11), (1, 0, 5, -2), (0, 1, 32, 6)];
    let store = library.store_mut();
    Ok(cases
        .map(|(fraction, places, gate, up)| {
            (
                Specified::value(GateTable::new(Fraction(fraction)), store),
                Specified::value(Places(places), store),
                Specified::value(Integer::from(gate), store),
                Specified::value(Integer::from(up), store),
            )
        })
        .into())
}

/// No rows, one, and several with weights of both signs and of zero.
pub(super) fn mixtures(library: &mut Library) -> Supply<TwoVectorsAndRows> {
    let rows =
        |rows: &[&[i64]]| -> Vec<Vec<Integer>> { rows.iter().map(|row| integers(row)).collect() };
    let cases = [
        (integers(&[]), rows(&[])),
        (integers(&[3]), rows(&[&[7, -9]])),
        (integers(&[2, 0, -1]), rows(&[&[10, 0], &[-5, 3], &[100, 100]])),
    ];
    let store = library.store_mut();
    Ok(cases
        .into_iter()
        .map(|(weights, rows)| (Specified::value(weights, store), Specified::value(rows, store)))
        .collect())
}

/// Weights and the rows they weigh.
pub(super) type TwoVectorsAndRows = (Specified<List<Signed>>, Specified<List<List<Signed>>>);
