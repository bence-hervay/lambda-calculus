//! How far below the best token a classifier scores every token in
//! floating point: far enough for a draw by a sampling table to see every
//! token it can give.

use crate::components::control::sample::{SamplingTable, TableOptions};
use crate::number::{Integer, Natural};

/// The tokens a classifier scores in floating point beside those that may
/// be the best: every token whose integer logit, its score times
/// `2^logits` rounded to the nearest integer, is fewer than `entries`
/// below the greatest. A draw by a [`SamplingTable`] of `entries` weights
/// at most, made for logits of `logits` bits after the point, gives a
/// token a weight only within that distance, so it draws among those
/// candidates as it would among every token: the same token, and the same
/// state of the generator after.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Reach {
    /// The bits after the point of a logit.
    pub logits: u32,
    /// The distance below the greatest logit within which every token is
    /// scored: the entries of the longest table a draw may use.
    pub entries: u64,
}

impl Reach {
    /// The best token alone, for no draw: the candidates of the first
    /// pass, with logits of as many bits as the library's sampler takes by
    /// default.
    pub const BEST: Self = Self { logits: TableOptions::DEFAULT.logits, entries: 0 };

    /// The most bits after the point a logit is read with, as many as the
    /// sampler reads.
    pub const MAXIMUM_LOGITS: u32 = TableOptions::MAXIMUM_LOGITS;

    /// The reach of `table`, made for logits of `logits` bits after the
    /// point: as many entries as it has.
    #[must_use]
    pub fn of(table: &SamplingTable, logits: u32) -> Self {
        Self { logits, entries: u64::try_from(table.entries().len()).unwrap_or(u64::MAX) }
    }

    /// Whether a draw by `table`, made for logits of `logits` bits after
    /// the point, sees only tokens of this reach.
    #[must_use]
    pub fn covers(self, table: &SamplingTable, logits: u32) -> bool {
        let wanted = Self::of(table, logits);
        self.logits == wanted.logits && wanted.entries <= self.entries
    }

    /// `⌈entries · 2^(1 + q − L − logits)⌉`: how far below the greatest
    /// lower end of the first pass, in its units of `2^(L − q)` and
    /// doubled, an upper end may be and its token still be scored, for a
    /// stream of `fraction` (`q`) fractional bits and rows whose least
    /// scale is `2^lowest` (`L`).
    #[must_use]
    pub fn margin(self, fraction: u32, lowest: i32) -> Natural {
        let exponent = 1 + i64::from(fraction) - i64::from(lowest) - i64::from(self.logits);
        let entries = Integer::from(Natural::from(self.entries));
        let margin = match u64::try_from(exponent) {
            Ok(places) => entries.shift_left(places),
            // The ceiling of the quotient, as the floor of its negation.
            Err(_) => -(-entries).shift_right_floored(exponent.unsigned_abs()),
        };
        margin.magnitude()
    }
}

impl Default for Reach {
    fn default() -> Self {
        Self::BEST
    }
}
