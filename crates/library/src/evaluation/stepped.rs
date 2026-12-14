//! The roots a staged evaluator holds to the end of a step, each given up
//! sooner if the cell that holds it is dropped first, and those it holds
//! until their cells are dropped, across the ends of steps.

use std::collections::HashSet;
use std::mem;
use std::sync::{Arc, Mutex, PoisonError};

use lambda_reduce::RootId;

use super::shared::TermCell;

/// The roots held to the end of the step, and the queue on which a cell
/// that holds one of them puts it when the cell is dropped: a native
/// definition that made a cell for a value, or for a value prepared, and
/// has returned can reach the value's root no more, so it is given up
/// before the next application rather than at the end of the step, and
/// what only it kept alive, such as the tables a preparation made, is
/// reclaimed by the next collection.
#[derive(Default)]
pub(crate) struct Stepped {
    /// Every root held to the end of the step and not given up yet.
    roots: Vec<RootId>,
    /// Every root held until its cell is dropped, across the ends of
    /// steps: the roots of applications whose results are carried.
    carried: Vec<RootId>,
    dropped: Arc<Dropped>,
}

/// Roots whose cells were dropped, waiting to be given up.
#[derive(Default)]
pub(crate) struct Dropped(Mutex<Vec<RootId>>);

impl Dropped {
    /// Puts `root` on the queue.
    pub(crate) fn push(&self, root: RootId) {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).push(root);
    }

    /// Takes every root off the queue.
    fn take(&self) -> Vec<RootId> {
        mem::take(&mut *self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

impl Stepped {
    /// Holds `root`, made at step `step`, to the end of the step, and in
    /// `cell` until the cell is dropped.
    pub(crate) fn hold(&mut self, cell: &TermCell, step: u64, root: RootId) {
        self.roots.push(root);
        cell.hold_for_the_step(step, root, &self.dropped);
    }

    /// Holds `root` in `cell` until the cell is dropped, across the ends
    /// of steps. Gives back the root the cell held so before, if this held
    /// it, which is held no longer: a root of a session since replaced is
    /// passed over.
    pub(crate) fn carry(&mut self, cell: &TermCell, root: RootId) -> Option<RootId> {
        self.carried.push(root);
        let before = cell.hold_returned(root, &self.dropped)?;
        let place = self.carried.iter().position(|&held| held == before)?;
        Some(self.carried.swap_remove(place))
    }

    /// The roots held whose cells were dropped since this was last asked,
    /// held no longer. A root that is not held, because the step it was
    /// made in is finished or the session it was made in was replaced, is
    /// passed over.
    pub(crate) fn dropped(&mut self) -> Vec<RootId> {
        let dropped: HashSet<RootId> = self.dropped.take().into_iter().collect();
        if dropped.is_empty() {
            return Vec::new();
        }
        let mut given_up = Vec::new();
        for roots in [&mut self.roots, &mut self.carried] {
            roots.retain(|root| {
                let kept = !dropped.contains(root);
                if !kept {
                    given_up.push(*root);
                }
                kept
            });
        }
        given_up
    }

    /// Every root held to the end of the step, and every root held until
    /// its cell was dropped whose cell is dropped, held no longer: the step
    /// is finished.
    pub(crate) fn finish(&mut self) -> Vec<RootId> {
        let mut given_up = self.dropped();
        given_up.append(&mut self.roots);
        given_up
    }

    /// The number of roots held to the end of the step.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.roots.len()
    }

    /// The number of roots held until their cells are dropped.
    #[cfg(test)]
    pub(crate) fn carried(&self) -> usize {
        self.carried.len()
    }
}
