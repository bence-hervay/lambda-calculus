//! The steppers with a budget: normal order is the judge every other
//! engine is held to, and the other strategies run the same way.

use lambda_reduce::{MachineMetrics, Stepper, Strategy};
use lambda_term::analysis::measure;
use lambda_term::{TermId, TermStore};

use super::effort::Effort;

/// The most nodes a stepper may add to the store in one run. A term that
/// grows with every step grows fast, and little is learnt from it; and a
/// step searches the term for its redex in time that grows with the term,
/// which the stepper does not count, at a millisecond a step on terms of a
/// few hundred thousand nodes. The limit keeps that search short.
pub const GROWTH: usize = 50_000;

/// How a run of a stepper ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Run {
    /// The strategy has nothing left to do: for normal and applicative
    /// order the term is normal, for the weak strategies it is a value of
    /// their kind.
    Stopped {
        /// The term it stopped at.
        term: TermId,
        /// The beta-steps that led there.
        beta_steps: u64,
    },
    /// The fuel ran out with a redex left.
    OutOfFuel,
    /// The store grew by more than [`GROWTH`] nodes first.
    TooLarge {
        /// The term the run had come to.
        term: TermId,
    },
}

impl Run {
    /// The term the run stopped at, if it did.
    pub const fn stopped(self) -> Option<TermId> {
        match self {
            Self::Stopped { term, .. } => Some(term),
            Self::OutOfFuel | Self::TooLarge { .. } => None,
        }
    }
}

/// The largest tree, in nodes, of the term a run that outgrows the store
/// may have come to for the machine still to be run.
pub const EXPLOSIVE_TREE_NODES: u64 = 1 << 24;

/// Whether a run outgrew the store's limit at a term whose tree is larger
/// than [`EXPLOSIVE_TREE_NODES`]. A normal form the term comes to, if it
/// comes to one, can be beyond any read-back, and the machine's read-back
/// takes no limit and no fuel, so the machine is not run on it. Normal
/// order puts off the arguments where such trees grow; applicative order,
/// which reduces them first, shows them sooner.
pub fn explodes(store: &TermStore, run: Run) -> bool {
    match run {
        Run::TooLarge { term } => measure(store, term).tree_nodes > EXPLOSIVE_TREE_NODES,
        Run::Stopped { .. } | Run::OutOfFuel => false,
    }
}

/// The most nodes a run of the machine may add to the store for each
/// instruction it counts, beyond [`READ_BACK_ALLOWANCE`], for its read-back
/// to be held to that count. Reading back builds a few nodes for each
/// instruction that evaluated what it reads, but it moves a normal form it
/// has read before to another depth without an instruction at all
/// (`read_back_cost.rs`).
pub const READ_BACK_NODES_PER_INSTRUCTION: u64 = 8;

/// The nodes a run of the machine may add to the store whatever it counts.
pub const READ_BACK_ALLOWANCE: u64 = 1 << 14;

/// Whether a run of the machine that added `added` nodes to the store at
/// the cost `metrics` counts read back far more than it counted. Its
/// reruns would do the same work, without a node to show for it.
pub fn outruns_its_count(added: usize, metrics: &MachineMetrics) -> bool {
    added as u64 > READ_BACK_NODES_PER_INSTRUCTION * metrics.instructions + READ_BACK_ALLOWANCE
}

/// Runs `strategy` from `term` for at most `fuel` steps, counting them in
/// `effort`.
///
/// # Panics
///
/// Panics if a step fails: the terms of the campaign are far from the
/// stepper's limits.
pub fn run(
    strategy: Strategy,
    store: &mut TermStore,
    term: TermId,
    fuel: u64,
    effort: &mut Effort,
) -> Run {
    run_along(strategy, store, term, fuel, effort, |_| {})
}

/// Runs normal order from `term` for at most `fuel` steps.
pub fn normal_order(store: &mut TermStore, term: TermId, fuel: u64, effort: &mut Effort) -> Run {
    run(Strategy::NormalOrder, store, term, fuel, effort)
}

/// Runs normal order from `term` for at most `fuel` steps, and returns
/// every term on the way too, `term` first.
pub fn normal_order_path(
    store: &mut TermStore,
    term: TermId,
    fuel: u64,
    effort: &mut Effort,
) -> (Run, Vec<TermId>) {
    let mut path = vec![term];
    let run = run_along(Strategy::NormalOrder, store, term, fuel, effort, |next| path.push(next));
    (run, path)
}

/// [`run`], handing every term reached by a step to `reached`.
fn run_along(
    strategy: Strategy,
    store: &mut TermStore,
    term: TermId,
    fuel: u64,
    effort: &mut Effort,
    mut reached: impl FnMut(TermId),
) -> Run {
    let start = store.len();
    let mut stepper = Stepper::new(strategy);
    let mut current = term;
    for beta_steps in 0..=fuel {
        let step = stepper.step(store, current).unwrap_or_else(|error| panic!("{error}"));
        let Some(step) = step else {
            return Run::Stopped { term: current, beta_steps };
        };
        if beta_steps == fuel {
            return Run::OutOfFuel;
        }
        effort.beta_steps += 1;
        current = step.term;
        reached(current);
        if store.len() - start > GROWTH {
            return Run::TooLarge { term: current };
        }
    }
    unreachable!("the loop returns at the last step")
}
