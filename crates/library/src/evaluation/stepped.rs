//! The roots a staged evaluator holds to the end of a step, each given up
//! sooner if the cell that holds it is dropped first.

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
        self.roots.retain(|root| {
            let kept = !dropped.contains(root);
            if !kept {
                given_up.push(*root);
            }
            kept
        });
        given_up
    }

    /// Every root held, held no longer: the step is finished.
    pub(crate) fn finish(&mut self) -> Vec<RootId> {
        let _ = self.dropped.take();
        mem::take(&mut self.roots)
    }

    /// The number of roots held.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.roots.len()
    }
}
