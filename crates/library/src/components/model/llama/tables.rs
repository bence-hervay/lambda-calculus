//! The functions the model reads from tables: powers of two below one,
//! the gate function, and the rotary positions' cosines and sines.
//!
//! Each table is computed once, natively in `f64`, and is data of the
//! model from then on: a term holds the table, not the formula, so the
//! formula's last bit on some other machine does not matter.

use super::widths::Fraction;
use crate::number::{Integer, Natural};

/// `round(2^power · 2^(−d / 2^exponent))` for every `d` from zero to the
/// first that gives zero, and zero after: the base-2 exponential of the
/// softmax, with `d` a score's distance below the greatest of its row.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PowerTable {
    entries: Vec<Natural>,
}

impl PowerTable {
    /// The table for distances at `exponent` and powers at `power`.
    ///
    /// # Panics
    ///
    /// Panics if `power` is more than 62 or `exponent` more than 20: the
    /// table is computed in `f64` and has `(power + 1) · 2^exponent + 2`
    /// entries.
    #[must_use]
    pub fn new(exponent: Fraction, power: Fraction) -> Self {
        assert!(power.0 <= 62 && exponent.0 <= 20, "a table that f64 and memory can hold");
        let one = 2_f64.powi(power.0 as i32);
        let step = 2_f64.powi(exponent.0 as i32);
        // 2^(power − d/step) is a half at d = (power + 1) · step, which
        // rounds away from zero to one, and below a half after it.
        let length = (u64::from(power.0) + 1) * (1_u64 << exponent.0) + 2;
        let entries = (0..length)
            .map(|d| Natural::from((one * (-(d as f64) / step).exp2()).round() as u64))
            .collect();
        Self { entries }
    }

    /// `2^−d` at the table's fractions: zero past the table.
    #[must_use]
    pub fn get(&self, distance: &Natural) -> Natural {
        usize::try_from(distance)
            .ok()
            .and_then(|d| self.entries.get(d))
            .cloned()
            .unwrap_or_else(Natural::zero)
    }

    /// Every entry, the last of them zero.
    #[must_use]
    pub fn entries(&self) -> &[Natural] {
        &self.entries
    }

    /// The table of `entries`, as a term holds it.
    pub(super) const fn of(entries: Vec<Natural>) -> Self {
        Self { entries }
    }
}

/// The gate function on numbers whose magnitude is below this many ones;
/// outside, zero below and the identity above.
pub const GATE_LIMIT: i64 = 16;

/// `round(2^f · silu(g / 2^f))` for every `g` at the gate's fraction `f`
/// with `|g| < GATE_LIMIT · 2^f`, where `silu(x) = x / (1 + e^−x)`; zero
/// below and `g` itself above, which is what the formula gives there for
/// `f` up to 18.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GateTable {
    limit: i64,
    entries: Vec<Integer>,
}

impl GateTable {
    /// The table for gates at `gate`.
    ///
    /// # Panics
    ///
    /// Panics if `gate` is more than 18.
    #[must_use]
    pub fn new(gate: Fraction) -> Self {
        assert!(gate.0 <= 18, "a gate the table is exact for");
        let one = 2_f64.powi(gate.0 as i32);
        let limit = GATE_LIMIT << gate.0;
        let entries = (-limit..limit)
            .map(|g| {
                let x = g as f64 / one;
                Integer::from((one * (x / (1.0 + (-x).exp()))).round() as i64)
            })
            .collect();
        Self { limit, entries }
    }

    /// The gate function of `g`.
    #[must_use]
    pub fn get(&self, g: &Integer) -> Integer {
        match i64::try_from(g) {
            Ok(small) if small < -self.limit => Integer::zero(),
            Ok(small) if small < self.limit => {
                let index = usize::try_from(small + self.limit)
                    .unwrap_or_else(|_| unreachable!("within the table"));
                self.entries[index].clone()
            }
            Ok(_) => g.clone(),
            Err(_) if g.is_negative() => Integer::zero(),
            Err(_) => g.clone(),
        }
    }

    /// The first gate above the table, `GATE_LIMIT · 2^f`: the table holds
    /// the gates from its negation up to it, that one excluded.
    #[must_use]
    pub const fn limit(&self) -> i64 {
        self.limit
    }

    /// The entries, from the gate `−limit` up.
    #[must_use]
    pub fn entries(&self) -> &[Integer] {
        &self.entries
    }

    /// The table of `entries` from the gate `−limit` up, as a term holds
    /// it, or none if there are not `2 · limit` of them.
    pub(super) fn of(limit: i64, entries: Vec<Integer>) -> Option<Self> {
        let length = usize::try_from(limit.checked_mul(2)?).ok()?;
        (entries.len() == length).then_some(Self { limit, entries })
    }
}

/// The cosine and sine of the angle of every pair at every position of
/// the context: `round(2^f · cos(t · base^(−2p / head width)))` and the
/// same with the sine, in `f64`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RotaryTable {
    pairs: usize,
    entries: Vec<(Integer, Integer)>,
}

impl RotaryTable {
    /// The table for `positions` positions of `pairs` pairs, with the
    /// rotary base `base`, at `rotary`.
    #[must_use]
    pub fn new(positions: usize, pairs: usize, base: f64, rotary: Fraction) -> Self {
        let one = 2_f64.powi(rotary.0 as i32);
        let head_width = (2 * pairs) as f64;
        let entries = (0..positions)
            .flat_map(|position| {
                (0..pairs).map(move |pair| {
                    let angle = position as f64 * base.powf(-((2 * pair) as f64) / head_width);
                    let cosine = (one * angle.cos()).round() as i64;
                    let sine = (one * angle.sin()).round() as i64;
                    (Integer::from(cosine), Integer::from(sine))
                })
            })
            .collect();
        Self { pairs, entries }
    }

    /// The cosine and sine of every pair at `position`.
    ///
    /// # Panics
    ///
    /// Panics if `position` is past the table.
    #[must_use]
    pub fn row(&self, position: usize) -> &[(Integer, Integer)] {
        &self.entries[position * self.pairs..(position + 1) * self.pairs]
    }

    /// The positions the table has rows for.
    #[must_use]
    pub fn positions(&self) -> usize {
        self.entries.len().checked_div(self.pairs).unwrap_or(0)
    }
}
