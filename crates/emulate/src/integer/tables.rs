//! The functions the integer model reads from tables: powers of two below
//! one, the gate function, and the rotary positions' cosines and sines.
//!
//! Each table is computed once, natively in `f64`, and is data of the
//! model from then on: a term holds the table, not the formula, so the
//! formula's last bit on some other machine does not matter.

use super::options::Fraction;

/// `round(2^power · 2^(−d / 2^exponent))` for every `d` from zero to the
/// first that gives zero, and zero after: the base-2 exponential of the
/// softmax, with `d` a score's distance below the greatest of its row.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PowerTable {
    entries: Vec<i64>,
}

impl PowerTable {
    /// The table for distances at `exponent` and powers at `power`.
    ///
    /// # Panics
    ///
    /// Panics if `power` is more than 62 or `exponent` more than 20.
    #[must_use]
    pub fn new(exponent: Fraction, power: Fraction) -> Self {
        assert!(power.0 <= 62 && exponent.0 <= 20, "a table that fits an i64 and memory");
        let one = 2_f64.powi(power.0 as i32);
        let step = 2_f64.powi(exponent.0 as i32);
        // 2^(power − d/step) is a half at d = (power + 1) · step, which
        // rounds away from zero to one, and below a half after it.
        let length = (u64::from(power.0) + 1) * (1_u64 << exponent.0) + 2;
        let entries =
            (0..length).map(|d| (one * (-(d as f64) / step).exp2()).round() as i64).collect();
        Self { entries }
    }

    /// `2^−d` at the table's widths.
    #[must_use]
    pub fn get(&self, distance: u64) -> i64 {
        usize::try_from(distance).ok().and_then(|d| self.entries.get(d)).copied().unwrap_or(0)
    }

    /// The distances with a non-zero entry, and the first that has none.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Never: a table has at least the entry for zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// The gate function on numbers whose magnitude is below this many ones;
/// outside, zero below and the identity above.
pub const GATE_LIMIT: i64 = 16;

/// `round(2^f · silu(g / 2^f))` for every `g` at `gate` with `|g| <
/// GATE_LIMIT · 2^f`, where `silu(x) = x / (1 + e^−x)`; zero below and `g`
/// itself above, which is what the formula gives there for `f` up to 18.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct GateTable {
    limit: i64,
    entries: Vec<i64>,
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
                (one * (x / (1.0 + (-x).exp()))).round() as i64
            })
            .collect();
        Self { limit, entries }
    }

    /// The gate function of `g`.
    #[must_use]
    pub fn get(&self, g: i64) -> i64 {
        if g < -self.limit {
            0
        } else if g >= self.limit {
            g
        } else {
            self.entries
                [usize::try_from(g + self.limit).unwrap_or_else(|_| unreachable!("in range"))]
        }
    }
}

/// The cosine and sine of the angle of every pair at one position, at
/// `rotary`: `round(2^f · cos(t · θ^(−2p / head width)))` and the same
/// with the sine, in `f64`.
#[must_use]
pub fn rotary_row(position: u32, pairs: usize, base: f64, rotary: Fraction) -> Vec<(i64, i64)> {
    let one = 2_f64.powi(rotary.0 as i32);
    let head_width = (2 * pairs) as f64;
    (0..pairs)
        .map(|pair| {
            let angle = f64::from(position) * base.powf(-((2 * pair) as f64) / head_width);
            ((one * angle.cos()).round() as i64, (one * angle.sin()).round() as i64)
        })
        .collect()
}
