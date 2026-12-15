//! What each application of a run left forced for the applications after
//! it: the run's session made again from the plan of its term, every
//! application reduced twice in a row.
//!
//! The applications of a run share what their session holds: a
//! component's term, the constants, the values prepared from them, and
//! every closed computation the machine runs at most once. What one
//! application forces of those, the applications after it find forced, so
//! its beta-steps in the run depend on what came before it. Reduced again
//! straight after, with everything it needs forced, an application costs
//! only its own work; if it costs less than the first time, the first time
//! it forced something the session keeps, and it *touched* the session.
//! An application that touched nothing, and whose root no later
//! application reads, can be left out of the run's term and its result put
//! in its place, and every application after it costs what it did.

use lambda_reduce::{Fuel, ReadBackLimit, Session, SessionError, SessionOptions};
use lambda_term::{NodeLimit, TermStore};

use super::chain::{Definition, plan};
use super::entry::{Cost, EntryIndex};
use super::unpack::{Sources, UnpackError, Unpacker};

/// An application of a run reduced in the session its term stands for, and
/// again at once after it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ReducedTwice {
    /// The application.
    pub entry: EntryIndex,
    /// What it cost the first time: its cost in the run, unless the run's
    /// session gave up something that this one, which releases nothing,
    /// still holds.
    pub first: Cost,
    /// What it cost the second time.
    pub again: Cost,
    /// Whether a later application reads its root, as the page a loop
    /// shows its text on is passed from one append to the next: one that
    /// does reads the application's state in the session, which its result
    /// entered as a term is not.
    pub read_later: bool,
}

impl ReducedTwice {
    /// Whether the first time forced something of the session that the
    /// second found forced: fewer beta-steps the second time.
    #[must_use]
    pub const fn touched(self) -> bool {
        self.again.beta_steps != self.first.beta_steps
    }
}

impl Unpacker {
    /// Every application the run reduced, in order, reduced twice in a
    /// session that holds the roots of the run's term, its constants made
    /// as terms, each within `limit` nodes: what it cost in the run, and
    /// what it costs once everything it needs is forced.
    ///
    /// # Errors
    ///
    /// Fails where [`chain`](Self::chain) does, and if the session meets a
    /// limit of the machine.
    pub fn reduce_twice(
        &mut self,
        sources: Sources<'_, '_>,
        limit: NodeLimit,
    ) -> Result<Vec<ReducedTwice>, UnpackError> {
        let plan = plan(sources.journal)?;
        let options =
            SessionOptions { machine: self.normalizer.options(), ..SessionOptions::DEFAULT };
        let mut session = Session::new(options);
        let mut roots = Vec::with_capacity(plan.definitions.len());
        for definition in &plan.definitions {
            let root = match definition {
                Definition::Apply { function, arguments } => {
                    let arguments: Vec<_> = arguments.iter().map(|&place| roots[place]).collect();
                    session.apply(roots[*function], &arguments).map_err(machine)?
                }
                Definition::Component(component) => {
                    let mut store = TermStore::new();
                    let term = self.component_term(sources, *component, &mut store)?;
                    session.enter(&store, term).map_err(machine)?
                }
                Definition::Library(name) => {
                    let mut store = TermStore::new();
                    let term = self.definition_term(sources, name, &mut store)?;
                    session.enter(&store, term).map_err(machine)?
                }
                Definition::Argument(argument) => {
                    let mut store = TermStore::new();
                    let term = self.argument_term(sources, *argument, &mut store)?;
                    if !limit.allows(store.len() as u64) {
                        let nodes = store.len() as u64;
                        return Err(UnpackError::ChainTooLarge { nodes, limit });
                    }
                    session.enter(&store, term).map_err(machine)?
                }
            };
            roots.push(root);
        }
        // The bindings a later application reads.
        let mut read = vec![false; plan.definitions.len()];
        for definition in &plan.definitions {
            if let Definition::Apply { function, arguments } = definition {
                read[*function] = true;
                for &argument in arguments {
                    read[argument] = true;
                }
            }
        }
        let mut reduced = Vec::with_capacity(plan.applications.len());
        for &(entry, place) in &plan.applications {
            let first = session
                .normalize(roots[place], Fuel::UNLIMITED, ReadBackLimit::UNLIMITED)
                .map_err(machine)?;
            let Definition::Apply { function, arguments } = &plan.definitions[place] else {
                unreachable!("an application of the plan is bound to one")
            };
            let arguments: Vec<_> = arguments.iter().map(|&place| roots[place]).collect();
            let again = session.apply(roots[*function], &arguments).map_err(machine)?;
            let second = session
                .normalize(again, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED)
                .map_err(machine)?;
            session.release(again).map_err(machine)?;
            reduced.push(ReducedTwice {
                entry,
                first: Cost::of(&first.metrics),
                again: Cost::of(&second.metrics),
                read_later: read[place],
            });
        }
        Ok(reduced)
    }
}

/// The error of a session that met a limit of the machine; any other is a
/// broken contract.
fn machine(error: SessionError) -> UnpackError {
    match error {
        SessionError::Machine(error) => UnpackError::Machine(error),
        other => panic!("a session replayed from a plan keeps its contract: {other}"),
    }
}
