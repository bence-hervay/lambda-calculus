//! A table of weights by distance below the greatest logit: made for a
//! temperature, cut, and made into a term.

use std::fmt;
use std::rc::Rc;

use lambda_term::TermStore;

use super::native::{Drawn, draw_weighted, weights_of};
use crate::cost::NodeLimit;
use crate::encoding::build::{Count, DataBuilder, Nodes};
use crate::number::{Integer, Natural};
use crate::reference::Specified;
use crate::typed::number::Binary;
use crate::typed::{Pair, Trie, Typed};

/// The weight of a logit at every distance below the greatest of its
/// row, in the logits' own units: `entries[d]` for a distance `d` within
/// the table, and zero past it.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct SamplingTable {
    entries: Vec<u64>,
}

/// How a table is made for a temperature.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct TableOptions {
    /// The temperature: a logit `d` below the greatest has the weight of
    /// `e^(−d / temperature)`, `d` in nats.
    pub temperature: f64,
    /// The bits after the binary point of a logit: the integer `z` is the
    /// logit `z / 2^logits` nats.
    pub logits: u32,
    /// The bits of the greatest weight, `2^power`: how finely the weights
    /// are told apart, and how far below the greatest a logit still has
    /// one.
    pub power: u32,
}

impl TableOptions {
    /// The temperature 1, logits with 8 bits after the point, as the
    /// integer models make them, and weights of up to 15 bits, as their
    /// softmax uses.
    pub const DEFAULT: Self = Self { temperature: 1.0, logits: 8, power: 15 };

    /// The most bits after the point a logit is read with.
    pub const MAXIMUM_LOGITS: u32 = 32;

    /// The most bits of the greatest weight, so that a sum of weights over
    /// as many logits as a `u32` counts fits a `u64`.
    pub const MAXIMUM_POWER: u32 = 31;
}

impl Default for TableOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The most entries a table may have, shaped like [`Fuel`]: a table of a
/// high temperature reaches far below the greatest logit.
///
/// [`Fuel`]: lambda_reduce::Fuel
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LengthLimit(usize);

impl LengthLimit {
    /// A million entries: a table at the temperature 300 with the default
    /// widths.
    pub const DEFAULT: Self = Self(1 << 20);

    /// No limit.
    pub const UNLIMITED: Self = Self(usize::MAX);

    /// At most `entries` entries.
    #[must_use]
    pub const fn entries(entries: usize) -> Self {
        Self(entries)
    }

    /// The most entries.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Why no table is made.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum TableError {
    /// The temperature is not a finite number above zero.
    Temperature {
        /// The temperature asked for.
        given: f64,
    },
    /// A logit is read with more bits after the point than a table holds.
    Logits {
        /// The bits asked for.
        given: u32,
    },
    /// The greatest weight has more bits than a table holds.
    Power {
        /// The bits asked for.
        given: u32,
    },
    /// The table would have more entries than the limit.
    TooLong {
        /// An upper bound on its entries, worked out before any is made.
        entries: u64,
        /// The limit.
        limit: LengthLimit,
    },
}

impl fmt::Display for TableError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Temperature { given } => {
                write!(formatter, "the temperature {given} is not a finite number above zero")
            }
            Self::Logits { given } => write!(
                formatter,
                "logits with {given} bits after the point, more than the {} a table reads",
                TableOptions::MAXIMUM_LOGITS
            ),
            Self::Power { given } => write!(
                formatter,
                "weights of {given} bits, more than the {} a table holds",
                TableOptions::MAXIMUM_POWER
            ),
            Self::TooLong { entries, limit } => write!(
                formatter,
                "the table takes up to {entries} entries, more than the limit of {}",
                limit.get()
            ),
        }
    }
}

impl std::error::Error for TableError {}

/// The term of a table would take more nodes than the limit allows.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TableTooLarge {
    /// An upper bound on the nodes the term adds to a store, as
    /// [`SamplingTable::term_nodes`] counts them.
    pub nodes: usize,
    /// The limit.
    pub limit: NodeLimit,
}

impl fmt::Display for TableTooLarge {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { nodes, limit } = self;
        let limit = limit.get();
        write!(
            formatter,
            "the term of the table takes up to {nodes} nodes, more than the limit of {limit}"
        )
    }
}

impl std::error::Error for TableTooLarge {}

impl SamplingTable {
    /// The table of `entries`, the weight at the distance 0 first.
    #[must_use]
    pub const fn new(entries: Vec<u64>) -> Self {
        Self { entries }
    }

    /// The table at a temperature: `round(2^power · e^(−d / (2^logits ·
    /// temperature)))` at every distance `d` from zero to the first that
    /// gives zero, computed once in `f64`. A term holds the table and not
    /// the formula, so that the last bit of the formula on some machine
    /// is no part of what is drawn. The length is bounded first, by the
    /// distance at which the weight falls below a half, and checked
    /// against `limit`.
    ///
    /// # Errors
    ///
    /// Fails if an option is out of its range, or the table could be
    /// longer than `limit`.
    pub fn exponential(options: TableOptions, limit: LengthLimit) -> Result<Self, TableError> {
        let TableOptions { temperature, logits, power } = options;
        if !(temperature.is_finite() && temperature > 0.0) {
            return Err(TableError::Temperature { given: temperature });
        }
        if logits > TableOptions::MAXIMUM_LOGITS {
            return Err(TableError::Logits { given: logits });
        }
        if power > TableOptions::MAXIMUM_POWER {
            return Err(TableError::Power { given: power });
        }
        // The distance in the logits' units over which a weight falls by e.
        let scale = 2_f64.powi(logits as i32) * temperature;
        // A weight is below a half, and rounds to zero, past this many
        // scales: 2^power · e^(−d / scale) < 1/2.
        let reach = scale * f64::from(power + 1) * std::f64::consts::LN_2;
        let bound = reach.floor() + 2.0;
        if bound > limit.get() as f64 {
            // A bound past every u64 is reported as the largest.
            let entries = if bound < u64::MAX as f64 { bound as u64 } else { u64::MAX };
            return Err(TableError::TooLong { entries, limit });
        }
        let one = 2_f64.powi(power as i32);
        let mut entries = Vec::with_capacity(bound as usize);
        for distance in 0..bound as u64 {
            let weight = (one * (-(distance as f64) / scale).exp()).round() as u64;
            if weight == 0 {
                break;
            }
            entries.push(weight);
        }
        Ok(Self { entries })
    }

    /// The weights by distance, the weight at the distance 0 first.
    #[must_use]
    pub fn entries(&self) -> &[u64] {
        &self.entries
    }

    /// The weight at `distance`: zero past the table.
    #[must_use]
    pub fn get(&self, distance: &Natural) -> u64 {
        usize::try_from(distance).ok().and_then(|d| self.entries.get(d)).copied().unwrap_or(0)
    }

    /// The table without its entries from the first below `minimum` on: a
    /// logit whose weight would be less than `minimum` is never drawn. With
    /// `minimum` a fraction of the weight at the distance 0, this is the
    /// cut by a least probability relative to the likeliest token, and it
    /// costs nothing in the term, which only grows shorter.
    #[must_use]
    pub fn cut_below(&self, minimum: u64) -> Self {
        let kept = self.entries.iter().take_while(|&&weight| weight >= minimum).count();
        Self { entries: self.entries[..kept].to_vec() }
    }

    /// The token drawn from `logits`, and the state after, as the term
    /// `sample_logits` draws it with this table.
    #[must_use]
    pub fn draw(&self, logits: &[Integer], state: Natural) -> Drawn {
        let weights = weights_of(logits, |distance| {
            Ok::<_, std::convert::Infallible>(Natural::from(self.get(&distance)))
        });
        match weights {
            Ok(weights) => draw_weighted(&weights, state),
            Err(never) => match never {},
        }
    }

    /// An upper bound on the nodes that [`term`](Self::term) adds to a
    /// store: every node it asks the store for, counted without making any.
    #[must_use]
    pub fn term_nodes(&self) -> usize {
        let mut count = Count(0);
        build(&self.entries, &mut count);
        count.0
    }

    /// The table as a term: the pair of its length and a trie from every
    /// distance within it to its weight, and to zero from every other,
    /// which below the table's keys goes on for ever, unfolded a node at a
    /// time as a lookup reaches it. `sample_logits` reads the length to
    /// give a logit past the table no weight without looking it up. The
    /// size is counted first ([`term_nodes`](Self::term_nodes)) and checked
    /// against `limit`, and only then is the term made.
    ///
    /// # Errors
    ///
    /// Fails with [`TableTooLarge`], having made nothing, if the upper
    /// bound on the nodes the term adds is more than `limit`.
    pub fn term(
        &self,
        store: &mut TermStore,
        limit: NodeLimit,
    ) -> Result<Specified<Pair<Binary, Trie<Binary>>>, TableTooLarge> {
        let nodes = self.term_nodes();
        if nodes > limit.get() {
            return Err(TableTooLarge { nodes, limit });
        }
        let term = build(&self.entries, store);
        let table = Rc::new(self.clone());
        let trie: Rc<dyn Fn(Natural) -> _> =
            Rc::new(move |distance: Natural| Ok(Natural::from(table.get(&distance))));
        let length = Natural::from(self.entries.len() as u64);
        Ok(Specified::new(Typed::assume(term), (length, trie)))
    }
}

/// Makes the pair of the length of `entries` and their trie with `nodes`.
fn build<N: Nodes>(entries: &[u64], nodes: &mut N) -> N::Node {
    let mut builder = DataBuilder::new(nodes);
    let zero = builder.numeral(0);
    let zero_everywhere = builder.constant(zero);
    let mut keyed = Vec::with_capacity(entries.len());
    for (distance, &weight) in entries.iter().enumerate() {
        keyed.push((distance as u64, builder.numeral(weight)));
    }
    let trie = builder.trie(&keyed, zero, zero_everywhere);
    let length = builder.numeral(entries.len() as u64);
    builder.pair(length, trie)
}
