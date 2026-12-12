//! Repeating the step until nothing is left to do, or a limit says stop.

use std::fmt;

use lambda_term::TermTree;

use super::limit::SizeLimit;
use super::{is_normal, step};
use crate::fuel::Fuel;

/// A term and the number of steps it took to reach it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Normalized {
    /// The normal form.
    pub tree: TermTree,
    /// The number of normal-order beta-steps that led to it.
    pub beta_steps: u64,
}

/// Why [`normalize`] stopped before the term was normal, and where.
///
/// Either way the term it stopped at is handed back: it is a term that the
/// one given reduces to, and `normalize` can be called on it to go on.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Unfinished {
    /// The fuel ran out with a redex left.
    OutOfFuel {
        /// The term reached, which is not normal.
        tree: TermTree,
        /// The number of steps that led to it: all the fuel there was.
        beta_steps: u64,
    },
    /// The term grew past the size limit, or was past it to begin with.
    TooLarge {
        /// The last term within the limit, or the term given if that is
        /// itself too large.
        tree: TermTree,
        /// The number of steps that led to it.
        beta_steps: u64,
        /// The number of nodes of the term that is too large: the next one,
        /// or the term given.
        nodes: usize,
        /// The limit that was in force.
        limit: SizeLimit,
    },
}

impl Unfinished {
    /// The term the run stopped at.
    #[must_use]
    pub fn tree(&self) -> &TermTree {
        match self {
            Self::OutOfFuel { tree, .. } | Self::TooLarge { tree, .. } => tree,
        }
    }

    /// The number of steps taken before the run stopped.
    #[must_use]
    pub fn beta_steps(&self) -> u64 {
        match self {
            Self::OutOfFuel { beta_steps, .. } | Self::TooLarge { beta_steps, .. } => *beta_steps,
        }
    }
}

impl fmt::Display for Unfinished {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfFuel { beta_steps, .. } => {
                write!(formatter, "the term is not normal after {beta_steps} steps, all the fuel")
            }
            Self::TooLarge { beta_steps: 0, nodes, limit, tree } if tree.size() == *nodes => {
                write!(formatter, "the term has {nodes} nodes, more than the limit of {limit}")
            }
            Self::TooLarge { beta_steps, nodes, limit, .. } => write!(
                formatter,
                "the term after step {} has {nodes} nodes, more than the limit of {limit}",
                beta_steps.saturating_add(1)
            ),
        }
    }
}

impl std::error::Error for Unfinished {}

/// Repeats [`step`] until the term is normal.
///
/// A term that is normal after exactly `fuel` steps is finished: running
/// out of fuel means that a redex was left.
///
/// # Errors
///
/// Returns [`Unfinished::OutOfFuel`] if a redex is left after `fuel` steps,
/// and [`Unfinished::TooLarge`] if the term has more nodes than `limit`
/// allows, at the start or after a step. A term that is too large is built
/// before it is measured: one step can square the size of a tree.
pub fn normalize(tree: &TermTree, fuel: Fuel, limit: SizeLimit) -> Result<Normalized, Unfinished> {
    let nodes = tree.size();
    if nodes > limit.get() {
        return Err(Unfinished::TooLarge { tree: tree.clone(), beta_steps: 0, nodes, limit });
    }
    let mut current = tree.clone();
    let mut beta_steps = 0;
    loop {
        if beta_steps == fuel.get() {
            return if is_normal(&current) {
                Ok(Normalized { tree: current, beta_steps })
            } else {
                Err(Unfinished::OutOfFuel { tree: current, beta_steps })
            };
        }
        let Some(next) = step(&current) else {
            return Ok(Normalized { tree: current, beta_steps });
        };
        let nodes = next.size();
        if nodes > limit.get() {
            return Err(Unfinished::TooLarge { tree: current, beta_steps, nodes, limit });
        }
        current = next;
        beta_steps += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn var(index: u32) -> TermTree {
        TermTree::var(index)
    }

    fn abs(body: TermTree) -> TermTree {
        TermTree::abs(body)
    }

    fn app(function: TermTree, argument: TermTree) -> TermTree {
        TermTree::app(function, argument)
    }

    fn identity() -> TermTree {
        abs(var(0))
    }

    fn omega() -> TermTree {
        let half = abs(app(var(0), var(0)));
        app(half.clone(), half)
    }

    const ROOMY: SizeLimit = SizeLimit::nodes(1_000);

    #[test]
    fn a_discarded_diverging_argument_does_not_matter() {
        // (λ. λ. 0) Ω  →  λ. 0
        let tree = app(abs(identity()), omega());
        assert_eq!(
            normalize(&tree, Fuel::steps(10), ROOMY),
            Ok(Normalized { tree: identity(), beta_steps: 1 })
        );
    }

    #[test]
    fn a_normal_form_needs_no_fuel() {
        for tree in [var(0), identity(), abs(app(var(0), identity())), app(var(1), var(0))] {
            assert_eq!(
                normalize(&tree, Fuel::steps(0), SizeLimit::nodes(100)),
                Ok(Normalized { tree: tree.clone(), beta_steps: 0 })
            );
        }
    }

    #[test]
    fn step_counts_are_exact() {
        // (λ. 0 0) (I I) → (I I) (I I) → I (I I) → I I → I
        let tree = app(abs(app(var(0), var(0))), app(identity(), identity()));
        assert_eq!(
            normalize(&tree, Fuel::steps(10), ROOMY),
            Ok(Normalized { tree: identity(), beta_steps: 4 })
        );
        assert_eq!(
            normalize(&tree, Fuel::steps(4), ROOMY),
            Ok(Normalized { tree: identity(), beta_steps: 4 }),
            "exactly enough"
        );
        // One step short: the last redex is left, and it is handed back.
        let last = app(identity(), identity());
        assert_eq!(
            normalize(&tree, Fuel::steps(3), ROOMY),
            Err(Unfinished::OutOfFuel { tree: last.clone(), beta_steps: 3 })
        );
        // Going on from there finishes the run.
        assert_eq!(
            normalize(&last, Fuel::steps(1), ROOMY),
            Ok(Normalized { tree: identity(), beta_steps: 1 })
        );
    }

    #[test]
    fn divergence_runs_out_of_fuel_and_says_where_it_was() {
        let stopped = normalize(&omega(), Fuel::steps(1_000), ROOMY).unwrap_err();
        assert_eq!(stopped, Unfinished::OutOfFuel { tree: omega(), beta_steps: 1_000 });
        assert_eq!(stopped.beta_steps(), 1_000);
        assert_eq!(stopped.tree(), &omega());
        assert_eq!(stopped.to_string(), "the term is not normal after 1000 steps, all the fuel");
        // With no fuel at all a redex is still a redex.
        assert_eq!(
            normalize(&omega(), Fuel::steps(0), ROOMY),
            Err(Unfinished::OutOfFuel { tree: omega(), beta_steps: 0 })
        );
    }

    #[test]
    fn a_term_that_blows_up_stops_at_the_last_term_within_the_limit() {
        // (λ. 0 0 0) (λ. 0 0 0) gains a copy of its half with every step:
        // 13 nodes, then 20, 27, 34, …
        let grower = abs(app(app(var(0), var(0)), var(0)));
        let tree = app(grower.clone(), grower.clone());
        assert_eq!(tree.size(), 13);
        let limit = SizeLimit::nodes(30);
        let stopped = normalize(&tree, Fuel::UNLIMITED, limit).unwrap_err();
        let Unfinished::TooLarge { tree: last, beta_steps, nodes, limit: reported } = &stopped
        else {
            panic!("{stopped:?}");
        };
        assert_eq!((*beta_steps, last.size(), *nodes, *reported), (2, 27, 34, limit));
        assert_eq!(*last, app(app(tree.clone(), grower.clone()), grower));
        assert_eq!(
            stopped.to_string(),
            "the term after step 3 has 34 nodes, more than the limit of 30"
        );
        // A limit it reaches exactly is not exceeded.
        let exact = normalize(&tree, Fuel::steps(2), SizeLimit::nodes(27)).unwrap_err();
        assert_eq!(exact, Unfinished::OutOfFuel { tree: last.clone(), beta_steps: 2 });
    }

    #[test]
    fn a_term_that_is_too_large_to_begin_with_is_refused_before_any_step() {
        let tree = app(identity(), var(0));
        let limit = SizeLimit::nodes(3);
        let refused = normalize(&tree, Fuel::steps(10), limit).unwrap_err();
        assert_eq!(
            refused,
            Unfinished::TooLarge { tree: tree.clone(), beta_steps: 0, nodes: 4, limit }
        );
        assert_eq!(refused.to_string(), "the term has 4 nodes, more than the limit of 3");
        // Even a normal form: nothing is looked at past the limit.
        let normal = app(var(1), app(var(0), var(0)));
        assert!(matches!(
            normalize(&normal, Fuel::steps(10), limit),
            Err(Unfinished::TooLarge { beta_steps: 0, nodes: 5, .. })
        ));
        assert_eq!(
            normalize(&tree, Fuel::steps(10), SizeLimit::nodes(4)),
            Ok(Normalized { tree: var(0), beta_steps: 1 })
        );
    }

    #[test]
    fn it_is_an_error_like_any_other() {
        let error: Box<dyn std::error::Error + Send + Sync> =
            Box::new(Unfinished::OutOfFuel { tree: omega(), beta_steps: 3 });
        assert!(error.source().is_none());
    }
}
