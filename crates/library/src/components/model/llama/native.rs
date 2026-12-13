//! Every component of the model computed natively, on run-time values:
//! the definition of what the terms compute. `⟦x⟧ₛ` is `x / 2^s` rounded
//! to the nearest, a half away from zero, as
//! [`Integer::shift_right_rounded`] rounds.

use super::tables::{GateTable, PowerTable};
use super::weights::{Multiplier, WeightMatrix};
use super::widths::{Fraction, Places};
use crate::TokenId;
use crate::number::{Integer, Natural};

/// `⟦x⟧_places`, or `x · 2^−places` for a negative number of places.
#[must_use]
pub fn shift_rounded(x: &Integer, places: Places) -> Integer {
    if places.0 >= 0 {
        x.shift_right_rounded(places.0.unsigned_abs())
    } else {
        x.shift_left(places.0.unsigned_abs())
    }
}

/// `⟦x · multiplier⟧_shift`.
#[must_use]
pub fn rescale(x: &Integer, multiplier: &Multiplier) -> Integer {
    let product = x * Integer::from(multiplier.multiplier.clone());
    product.shift_right_rounded(multiplier.shift)
}

/// `round(2^f / divisor)`, a half up, for the fraction `f`; zero for a
/// divisor of zero.
#[must_use]
pub fn reciprocal(divisor: &Natural, fraction: Fraction) -> Natural {
    if divisor.is_zero() {
        return Natural::zero();
    }
    let numerator = (Natural::one() << (u64::from(fraction.0) + 1)) + divisor;
    let (quotient, _) =
        numerator.divide(&(divisor << 1)).unwrap_or_else(|| unreachable!("not zero"));
    quotient
}

/// The exact dot product of `row` and `input`.
fn dot(row: &[Integer], input: &[Integer]) -> Integer {
    row.iter().zip(input).map(|(weight, x)| weight * x).sum()
}

/// Every row's exact dot product with `input`, rescaled by the row's
/// multiplier: `yᵢ = ⟦(Σⱼ wᵢⱼ xⱼ) · mᵢ⟧_(sᵢ)`.
///
/// # Panics
///
/// Panics if `input` is not as long as a row.
#[must_use]
pub fn apply(matrix: &WeightMatrix, input: &[Integer]) -> Vec<Integer> {
    assert_eq!(input.len(), matrix.columns(), "an input as long as a row");
    matrix
        .rows_with_multipliers()
        .map(|(row, multiplier)| rescale(&dot(row, input), multiplier))
        .collect()
}

/// The root-mean-square normalisation of `stream`: `r = ⌊√(Σ x² + ε)⌋`,
/// one reciprocal `ι = round(2^N / r)` at the fraction
/// `reciprocal_fraction`, and every entry `⟦x · ι⟧` shifted by `places`,
/// `N − A` for the normalised fraction `A` (see [`Widths`](super::Widths)).
#[must_use]
pub fn normalise(
    stream: &[Integer],
    epsilon: &Natural,
    reciprocal_fraction: Fraction,
    places: Places,
) -> Vec<Integer> {
    let squares: Natural = stream.iter().map(|x| x.magnitude() * x.magnitude()).sum();
    let root = (squares + epsilon).square_root();
    let inverse = Integer::from(reciprocal(&root, reciprocal_fraction));
    stream.iter().map(|x| shift_rounded(&(x * &inverse), places)).collect()
}

/// Every pair `(a, b)` of every head of `vector` turned by the angle whose
/// cosine and sine `row` holds for the pair, at the fraction `rotary`:
/// `(⟦a c − b s⟧_T, ⟦a s + b c⟧_T)`.
///
/// # Panics
///
/// Panics if `vector` is not made of heads of `2 · row.len()` entries.
#[must_use]
pub fn rotate(vector: &[Integer], row: &[(Integer, Integer)], rotary: Fraction) -> Vec<Integer> {
    let head_width = 2 * row.len();
    assert!(
        head_width > 0 && vector.len() % head_width == 0,
        "a vector of whole heads, each of a pair an angle"
    );
    let places = u64::from(rotary.0);
    vector
        .chunks_exact(2)
        .zip(row.iter().cycle())
        .flat_map(|(pair, (cosine, sine))| {
            let (a, b) = (&pair[0], &pair[1]);
            [
                (a * cosine - b * sine).shift_right_rounded(places),
                (a * sine + b * cosine).shift_right_rounded(places),
            ]
        })
        .collect()
}

/// What one query head receives from the positions kept: the exact
/// scores `z_u` of `query` against `keys`; every distance
/// `d_u = ⟦max z − z_u⟧` shifted by `exponent`, to the fraction of the
/// table's input; the powers `e_u = 2^−d_u` from `powers`; one reciprocal
/// `ρ = round(2^(P + R) / Σ e)` at the fraction `reciprocal_fraction`,
/// `P + R`; and every entry `⟦ρ · Σ_u e_u v_u⟧` of what the head receives
/// shifted by `attended` (see [`Widths`](super::Widths)).
///
/// # Panics
///
/// Panics if there are no keys, or not as many values as keys.
#[must_use]
pub fn attend(
    query: &[Integer],
    keys: &[&[Integer]],
    values: &[&[Integer]],
    powers: &PowerTable,
    exponent: Places,
    reciprocal_fraction: Fraction,
    attended: Places,
) -> Vec<Integer> {
    assert!(!keys.is_empty() && keys.len() == values.len(), "a value for each of the keys");
    let scores: Vec<Integer> = keys.iter().map(|key| dot(query, key)).collect();
    let greatest = scores.iter().max().unwrap_or_else(|| unreachable!("there are keys"));
    let weights: Vec<Natural> = scores
        .iter()
        .map(|score| {
            let distance = shift_rounded(&(greatest - score), exponent);
            powers.get(&distance.magnitude())
        })
        .collect();
    let sum: Natural = weights.iter().sum();
    let inverse = Integer::from(reciprocal(&sum, reciprocal_fraction));
    let weights: Vec<Integer> = weights.into_iter().map(Integer::from).collect();
    (0..values[0].len())
        .map(|entry| {
            let weighted: Integer =
                weights.iter().zip(values).map(|(weight, value)| weight * &value[entry]).sum();
            shift_rounded(&(weighted * &inverse), attended)
        })
        .collect()
}

/// The gated unit of a feed-forward layer: `⟦σ(g) · u⟧` shifted by
/// `places`, `G + U − H` for the fractions of the gate, the up projection
/// and the unit (see [`Widths`](super::Widths)), for the gate function `σ`
/// of `gates`, entry by entry.
///
/// # Panics
///
/// Panics if `gate` and `up` are not as long as each other.
#[must_use]
pub fn gated(gate: &[Integer], up: &[Integer], gates: &GateTable, places: Places) -> Vec<Integer> {
    assert_eq!(gate.len(), up.len(), "a gate for every entry of the up projection");
    gate.iter().zip(up).map(|(g, u)| shift_rounded(&(gates.get(g) * u), places)).collect()
}

/// The gated unit of the squared rectifier, as `BitNet` has it:
/// `⟦max(g, 0)² · u⟧` shifted by `places`, `2G + U − H` for the
/// fractions of the gate, the up projection and the unit, entry by entry.
///
/// # Panics
///
/// Panics if `gate` and `up` are not as long as each other.
#[must_use]
pub fn squared_gated(gate: &[Integer], up: &[Integer], places: Places) -> Vec<Integer> {
    assert_eq!(gate.len(), up.len(), "a gate for every entry of the up projection");
    gate.iter()
        .zip(up)
        .map(|(g, u)| {
            let rectified = g.clone().max(Integer::zero());
            shift_rounded(&(&rectified * &rectified * u), places)
        })
        .collect()
}

/// `stream + added`, entry by entry, exactly.
///
/// # Panics
///
/// Panics if they are not as long as each other.
#[must_use]
pub fn residual(stream: &[Integer], added: &[Integer]) -> Vec<Integer> {
    assert_eq!(stream.len(), added.len(), "an addition as wide as the stream");
    stream.iter().zip(added).map(|(x, a)| x + a).collect()
}

/// The token of the first greatest logit.
///
/// # Panics
///
/// Panics if there are no logits, or more than a token's number can hold.
#[must_use]
pub fn choose(logits: &[Integer]) -> TokenId {
    let (index, _) = logits
        .iter()
        .enumerate()
        .reduce(|best, next| if next.1 > best.1 { next } else { best })
        .expect("a logit for at least one token");
    TokenId::from_index(index).expect("a token's number within a u32")
}
