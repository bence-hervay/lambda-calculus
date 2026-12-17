//! A spine of applications to sixteen variables, built in a fresh store.

use std::rc::Rc;
use std::time::{Duration, Instant};

use lambda_term::{Index, TermStore};

use crate::measure::{Counter, Counts};
use crate::workload::{Engine, Family, Mismatch, Problem, Size, Workload, WorkloadError};

/// The variables the arguments of the spine cycle through.
pub const VARIABLES: u32 = 16;

/// The most arguments a spine may have: a store numbers fewer than 2³²
/// nodes, and the variables take sixteen of them.
pub const MAXIMUM: Size = Size::new((1 << 32) - 1 - VARIABLES as u64);

/// `x₀ x₁ … x₁₅ x₀ x₁ …`: the first of sixteen variables applied to
/// arguments that cycle through all sixteen, each application built on
/// the last.
///
/// Every application is a new node, and its two words are the
/// application before it and one of a few variables: a long row of
/// values over a small alphabet, such as a row of weights, is a term of
/// this shape.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Spine {
    arguments: u64,
}

/// A spine built: the time it took and the nodes it added.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SpineBuilt {
    /// The time building the spine took.
    pub time: Duration,
    /// What it counted: the nodes created.
    pub counts: Counts,
}

impl Spine {
    /// The spine of `arguments` applications.
    #[must_use]
    pub const fn new(arguments: u64) -> Self {
        Self { arguments }
    }

    /// The nodes the spine takes: its variables and its applications.
    #[must_use]
    pub const fn nodes(self) -> u64 {
        self.arguments + VARIABLES as u64
    }

    /// Builds the spine in a fresh store, which it drops after the clock
    /// has stopped, and checks that it holds as many nodes as it should.
    ///
    /// # Errors
    ///
    /// Fails if the store holds another number of nodes.
    pub fn build(self) -> Result<SpineBuilt, Mismatch> {
        let mut store = TermStore::new();
        let started = Instant::now();
        let variables: Vec<_> = (0..VARIABLES).map(|index| store.var(Index::new(index))).collect();
        let mut spine = variables[0];
        let mut next = 0;
        for _ in 0..self.arguments {
            spine = store.app(spine, variables[next]);
            next = (next + 1) % variables.len();
        }
        let time = started.elapsed();
        let built = store.len() as u64;
        if built != self.nodes() {
            return Err(Mismatch {
                expected: format!("{} nodes", self.nodes()),
                found: format!("{built} nodes"),
            });
        }
        Ok(SpineBuilt { time, counts: Counts::default().with(Counter::NodesCreated, built) })
    }
}

/// The spine of `size` arguments.
///
/// # Errors
///
/// Fails if `size` is past [`MAXIMUM`].
pub fn problems(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    if size > MAXIMUM {
        return Err(WorkloadError::SizeTooLarge { size, maximum: MAXIMUM });
    }
    let name = format!("a spine of {} arguments over {VARIABLES} variables", size.get());
    Ok(vec![Problem::spine(name, Rc::new(Spine::new(size.get())))])
}

/// The spine on the store alone, at a size past 2²⁶ nodes: its table has
/// 2²⁷ buckets, and a hash that keeps one bit of a bucket fixed for this
/// shape has filled the half it uses, so that every new node is looked
/// for in the other half, thousands of groups away.
#[must_use]
pub fn workload() -> Workload {
    Workload {
        name: "store/spine-of-sixteen-variables".to_owned(),
        family: Family::Store,
        engine: Engine::Store,
        summary: "applications to sixteen variables, each built on the last, past 2^26 nodes, \
                  where a table whose hashes keep one bit fixed has filled half of its buckets"
            .to_owned(),
        size_unit: "arguments",
        size: Size::new(72 << 20),
        quick_size: Size::new(1 << 10),
        build: Box::new(problems),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spine_holds_its_variables_and_one_node_an_argument() {
        let built = Spine::new(100).build().unwrap();
        assert_eq!(built.counts.get(Counter::NodesCreated), Some(116));
        assert_eq!(Spine::new(0).build().unwrap().counts.get(Counter::NodesCreated), Some(16));
    }

    #[test]
    fn a_size_past_what_a_store_numbers_is_refused() {
        assert!(problems(Size::new(3)).is_ok());
        let size = Size::new(MAXIMUM.get() + 1);
        assert_eq!(
            problems(size).unwrap_err(),
            WorkloadError::SizeTooLarge { size, maximum: MAXIMUM }
        );
    }
}
