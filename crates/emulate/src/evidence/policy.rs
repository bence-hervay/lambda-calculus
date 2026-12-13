//! A policy that computes natively only what a ledger has evidence for.

use lambda_library::evaluation::{ComponentIdentity, Policy, Stage};

use super::ledger::{Evidence, Ledger, PositionsInARun};

/// What a component's evidence must hold before it is computed natively:
/// besides no disagreement at all.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Requirement {
    /// Comparisons that agreed.
    pub agreements: u64,
    /// Distinct positions after the first that comparisons agreed at: a
    /// later position reads a cache the first never had. It is asked only
    /// of a component applied at more than one position of a run, or not
    /// yet known not to be: one that runs have shown applied at a single
    /// position of a run that went on ([`PositionsInARun::One`]), as the
    /// encoding of a prompt is at the first, has no later position to be
    /// compared at.
    pub later_positions: usize,
}

impl Requirement {
    /// One agreeing comparison, and one at a position after the first for
    /// a component applied at more than one.
    pub const DEFAULT: Self = Self { agreements: 1, later_positions: 1 };

    /// Whether `evidence` meets it.
    #[must_use]
    pub fn met_by(&self, evidence: &Evidence) -> bool {
        let later = evidence.positions_in_a_run == PositionsInARun::One
            || evidence.later_positions() >= self.later_positions;
        evidence.disagreements == 0 && evidence.agreements >= self.agreements && later
    }
}

impl Default for Requirement {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Computes natively every component whose evidence in a ledger meets a
/// requirement, and stages every other one as `otherwise` says, except
/// that it never computes one natively: a component `otherwise` would
/// compute natively is compared instead, so that it earns its evidence.
pub struct EvidencePolicy<'l, F> {
    ledger: &'l Ledger,
    requirement: Requirement,
    otherwise: F,
}

impl<'l, F: FnMut(&ComponentIdentity) -> Stage> EvidencePolicy<'l, F> {
    /// The policy of `ledger` and `requirement`, with `otherwise` for the
    /// components without evidence.
    pub const fn new(ledger: &'l Ledger, requirement: Requirement, otherwise: F) -> Self {
        Self { ledger, requirement, otherwise }
    }

    /// Whether `component` has the evidence to be computed natively.
    #[must_use]
    pub fn has_evidence(&self, component: &ComponentIdentity) -> bool {
        self.ledger.get(component).is_some_and(|evidence| self.requirement.met_by(evidence))
    }
}

impl<F: FnMut(&ComponentIdentity) -> Stage> Policy for EvidencePolicy<'_, F> {
    fn stage(&mut self, component: &ComponentIdentity) -> Stage {
        if self.has_evidence(component) {
            return Stage::Native;
        }
        match (self.otherwise)(component) {
            Stage::Native => Stage::Compare,
            stage => stage,
        }
    }
}
