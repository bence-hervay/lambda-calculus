//! What a part, a step and its recomputation cost.

use lambda_reduce::MachineMetrics;

use super::super::shape::Sizes;
use super::POSITIONS;
use super::measure::{SMOLLM2_135M, STORIES260K, measure};
use crate::StandardLibrary;
use crate::cost::CostError;

/// What reducing something cost.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Cost {
    /// Its beta-steps.
    pub beta_steps: u64,
    /// The machine's instructions.
    pub instructions: u64,
    /// The most objects that survived one collection, on
    /// [`COLLECTING`](super::COLLECTING).
    pub peak_survivors: usize,
}

impl Cost {
    pub(super) fn of(metrics: &MachineMetrics) -> Self {
        Self {
            beta_steps: metrics.beta_steps,
            instructions: metrics.instructions,
            peak_survivors: metrics.peak_survivors,
        }
    }

    /// `count` such reductions one after another, each by a machine of its
    /// own: their work adds up, their memory does not.
    const fn times(self, count: u64) -> Self {
        Self {
            beta_steps: self.beta_steps.saturating_mul(count),
            instructions: self.instructions.saturating_mul(count),
            peak_survivors: self.peak_survivors,
        }
    }

    /// This reduction and then `other`, by machines of their own.
    pub(super) fn then(self, other: Self) -> Self {
        Self {
            beta_steps: self.beta_steps.saturating_add(other.beta_steps),
            instructions: self.instructions.saturating_add(other.instructions),
            peak_survivors: self.peak_survivors.max(other.peak_survivors),
        }
    }
}

/// When a step makes a part's applications.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum When {
    /// At every position.
    EveryPosition,
    /// Once, for the position whose scores are read.
    Read,
}

/// The rows of a product that were reduced, when it was not reduced
/// whole.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Scaled {
    /// The first rows reduced.
    pub rows: usize,
    /// The rows of the product.
    pub of: usize,
    /// What reducing those rows cost.
    pub measured: Cost,
}

/// One application of a part whose cost is the same at every position.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PartCost {
    /// The part at its size: `query 64 × 64`.
    pub part: String,
    /// How many times a step makes it.
    pub applications: u64,
    /// When.
    pub when: When,
    /// One application. If only some of its rows were reduced, its work
    /// is taken on in a straight line from them and half as many to all
    /// its rows, and its memory is theirs.
    pub cost: Cost,
    /// The rows reduced, if not all.
    pub scaled: Option<Scaled>,
}

/// One application of a part whose cost changes with the position: the
/// rotation by the position's angles, and a head's attention over the
/// positions kept.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct PositionalCost {
    /// The part at its size: `attend, a head of 8`.
    pub part: String,
    /// How many times a step makes it.
    pub applications: u64,
    /// One application at each of the [`POSITIONS`], in order.
    pub costs: Vec<Cost>,
}

impl PositionalCost {
    /// One application at `position`: measured at the [`POSITIONS`], and
    /// between two of them in proportion to the distance from each, its
    /// memory that of the earlier.
    pub(super) fn at(&self, position: usize) -> Cost {
        assert!(position > 0, "positions are counted from one");
        let measured = POSITIONS.iter().zip(&self.costs);
        let mut before = (POSITIONS[0], self.costs[0]);
        for (&next, &cost) in measured {
            if next == position {
                return cost;
            }
            if next > position {
                let (start, from) = before;
                let between = |a: u64, b: u64| {
                    let (span, along) = ((next - start) as u128, (position - start) as u128);
                    let a = a as u128;
                    let b = b as u128;
                    ((a * (span - along) + b * along + span / 2) / span) as u64
                };
                return Cost {
                    beta_steps: between(from.beta_steps, cost.beta_steps),
                    instructions: between(from.instructions, cost.instructions),
                    peak_survivors: from.peak_survivors,
                };
            }
            before = (next, cost);
        }
        panic!("position {position} is past the positions measured")
    }
}

/// What a step and its recomputation cost at the sizes of one model.
#[derive(Clone, PartialEq, Debug)]
pub struct ModelCosts {
    /// The model whose sizes these are.
    pub name: &'static str,
    /// Its sizes.
    pub sizes: Sizes,
    /// The parts that cost the same at every position, in the order of a
    /// step.
    pub parts: Vec<PartCost>,
    /// The parts whose cost changes with the position.
    pub positional: Vec<PositionalCost>,
}

impl ModelCosts {
    /// A step at `position`, one of the [`POSITIONS`], with the keys and
    /// values of the positions before it kept.
    ///
    /// # Panics
    ///
    /// Panics if `position` is not one of the [`POSITIONS`].
    #[must_use]
    pub fn cached(&self, position: usize) -> Cost {
        let index = POSITIONS.iter().position(|&p| p == position).expect("a position measured");
        let parts = self.parts.iter().map(|part| part.cost.times(part.applications));
        let positional =
            self.positional.iter().map(|part| part.costs[index].times(part.applications));
        parts.chain(positional).fold(Cost::default(), Cost::then)
    }

    /// Position `position` recomputed from the whole text: every part of
    /// every position up to it, and the scores of the last alone. The
    /// positional parts between the [`POSITIONS`] are estimated as
    /// [`PositionalCost`] says, so the result is exact only at the first.
    ///
    /// # Panics
    ///
    /// Panics if `position` is zero or past the last of the
    /// [`POSITIONS`].
    #[must_use]
    pub fn recomputed(&self, position: usize) -> Cost {
        let count = position as u64;
        let parts = self.parts.iter().map(|part| match part.when {
            When::EveryPosition => part.cost.times(part.applications * count),
            When::Read => part.cost.times(part.applications),
        });
        let positional = self
            .positional
            .iter()
            .flat_map(|part| (1..=position).map(move |at| part.at(at).times(part.applications)));
        parts.chain(positional).fold(Cost::default(), Cost::then)
    }

    /// Whether a part of the step was scaled from some of its rows.
    pub(super) fn scaled(&self) -> bool {
        self.parts.iter().any(|part| part.scaled.is_some())
    }
}

/// What a step with the cache costs against the same position recomputed
/// from the whole text, at the sizes of stories260K and of `SmolLM2`-135M.
/// The documentation of the group includes them as tables, and a test
/// holds the tables to what the library measures.
#[derive(Clone, PartialEq, Debug)]
pub struct RecomputeCosts {
    /// One table a model.
    pub models: Vec<ModelCosts>,
}

impl RecomputeCosts {
    /// Measures every part at the sizes of both models.
    ///
    /// # Errors
    ///
    /// Fails if a part does not reduce within its fuel or does not fit the
    /// machine.
    pub fn standard() -> Result<Self, CostError> {
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let models = [STORIES260K, SMOLLM2_135M]
            .iter()
            .map(|released| measure(&mut library, released))
            .collect::<Result<_, _>>()?;
        Ok(Self { models })
    }
}
