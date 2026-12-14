//! The trees, provenances and tweens of a reduction shown in motion, kept
//! while they are in use.

use lambda_diagram::Layouter;

use crate::motion::{Provenance, StepColours, Tree, TreeError, TreeLimit, Tween};
use crate::source::SteppedTerm;

/// Why a state cannot be shown in motion.
#[derive(Debug)]
pub(super) enum Unmoving {
    /// Its tree is larger than a motion follows: it is shown as a
    /// picture instead.
    TooLarge,
    /// Something is wrong.
    Failed(String),
}

impl From<TreeError> for Unmoving {
    fn from(error: TreeError) -> Self {
        match error {
            TreeError::TooLarge { .. } => Self::TooLarge,
            TreeError::Layout(error) => Self::Failed(error.to_string()),
        }
    }
}

/// What a reduction keeps for its motions.
#[derive(Debug, Default)]
pub(super) struct Motions {
    trees: Vec<(u64, Tree)>,
    provenances: Vec<(u64, Provenance)>,
    /// The layer, the state, whether it moves, and the tween.
    tweens: Vec<((usize, u64, bool), Tween)>,
}

/// The entries of each kind kept, the latest used.
const KEPT: usize = 8;

/// The entry under `key`, moved to the end as the latest used.
fn touch<K: PartialEq, T>(list: &mut Vec<(K, T)>, key: &K) -> bool {
    match list.iter().position(|(kept, _)| kept == key) {
        Some(found) => {
            let entry = list.remove(found);
            list.push(entry);
            true
        }
        None => false,
    }
}

fn keep<K, T>(list: &mut Vec<(K, T)>, key: K, value: T) {
    if list.len() >= KEPT {
        list.remove(0);
    }
    list.push((key, value));
}

fn find<'a, K: PartialEq, T>(list: &'a [(K, T)], key: &K) -> &'a T {
    &list.iter().find(|(kept, _)| kept == key).expect("kept just now").1
}

impl Motions {
    fn ensure_tree(
        &mut self,
        reduction: &SteppedTerm,
        state: u64,
        layouter: &mut Layouter,
    ) -> Result<(), Unmoving> {
        if !touch(&mut self.trees, &state) {
            let term = reduction.state(state);
            let tree = Tree::new(layouter, reduction.store(), term, TreeLimit::DEFAULT)?;
            keep(&mut self.trees, state, tree);
        }
        Ok(())
    }

    /// The provenance of the step from `state`, with the trees on either
    /// side of it.
    fn ensure_provenance(
        &mut self,
        reduction: &SteppedTerm,
        state: u64,
        layouter: &mut Layouter,
    ) -> Result<(), Unmoving> {
        self.ensure_tree(reduction, state, layouter)?;
        self.ensure_tree(reduction, state + 1, layouter)?;
        if !touch(&mut self.provenances, &state) {
            let step = reduction.step(state).ok_or_else(|| {
                Unmoving::Failed(format!("the reduction has no step from state {state}"))
            })?;
            let before = find(&self.trees, &state);
            let after = find(&self.trees, &(state + 1));
            let provenance = Provenance::new(before, after, step.redex, step.contractum)
                .map_err(|error| Unmoving::Failed(error.to_string()))?;
            keep(&mut self.provenances, state, provenance);
        }
        Ok(())
    }

    /// The tween of layer `layer` at `state`: the step from it if
    /// `moving`, or the state held still, in the colours of what the step
    /// before it made.
    pub(super) fn tween(
        &mut self,
        reduction: &SteppedTerm,
        (layer, state, moving): (usize, u64, bool),
        colours: &StepColours,
        layouter: &mut Layouter,
    ) -> Result<&Tween, Unmoving> {
        let key = (layer, state, moving);
        if !touch(&mut self.tweens, &key) {
            if state > 0 {
                self.ensure_provenance(reduction, state - 1, layouter)?;
            }
            // The step after, whose parts light up as this one settles,
            // unless there is none or it is too large to follow.
            let mut next = false;
            if moving {
                self.ensure_provenance(reduction, state, layouter)?;
                if reduction.step(state + 1).is_some() {
                    match self.ensure_provenance(reduction, state + 1, layouter) {
                        Ok(()) => next = true,
                        Err(Unmoving::TooLarge) => {}
                        Err(failed) => return Err(failed),
                    }
                    // Keep this step's trees the latest used.
                    self.ensure_provenance(reduction, state, layouter)?;
                }
            } else {
                self.ensure_tree(reduction, state, layouter)?;
            }
            let tree = find(&self.trees, &state);
            let previous = (state > 0).then(|| find(&self.provenances, &(state - 1)));
            let arrived = colours.arrived(tree, previous);
            let tween = if moving {
                let after = find(&self.trees, &(state + 1));
                let next = next.then(|| find(&self.provenances, &(state + 1)));
                Tween::new(
                    (tree, after),
                    (find(&self.provenances, &state), next),
                    &arrived,
                    colours,
                )
            } else {
                Tween::still(tree, &arrived, colours)
            };
            keep(&mut self.tweens, key, tween);
        }
        Ok(&self.tweens.last().expect("kept just now").1)
    }
}
