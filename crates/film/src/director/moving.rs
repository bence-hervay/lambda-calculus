//! The trees, provenances and tweens of a reduction shown in motion, kept
//! while they are in use.

use lambda_diagram::Layouter;

use crate::colour::Rgb;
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
#[derive(Debug)]
pub(super) struct Motions {
    /// The most positions a state it moves may have.
    limit: TreeLimit,
    trees: Vec<(u64, Tree)>,
    provenances: Vec<(u64, Provenance)>,
    /// The layer, the state, whether it moves, and the tween.
    tweens: Vec<((usize, u64, bool), Tween)>,
    /// The colours carried to the latest state they were carried to.
    carried: Option<(u64, Vec<Rgb>)>,
    /// The first step they could not be carried through, a state too
    /// large to follow on either side of it.
    uncarried: Option<u64>,
}

impl Default for Motions {
    fn default() -> Self {
        Self::new(TreeLimit::DEFAULT)
    }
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
    /// Motions of states of at most `limit` positions.
    pub(super) const fn new(limit: TreeLimit) -> Self {
        Self {
            limit,
            trees: Vec::new(),
            provenances: Vec::new(),
            tweens: Vec::new(),
            carried: None,
            uncarried: None,
        }
    }

    /// The tree of `state`.
    pub(super) fn tree(
        &mut self,
        reduction: &SteppedTerm,
        state: u64,
        layouter: &mut Layouter,
    ) -> Result<&Tree, Unmoving> {
        self.ensure_tree(reduction, state, layouter)?;
        Ok(find(&self.trees, &state))
    }

    /// The colours of `state`'s positions, carried from `initial`, the
    /// first state's, through every step before it: each position in the
    /// colour of the one it comes from.
    fn carried(
        &mut self,
        reduction: &SteppedTerm,
        state: u64,
        initial: &[Rgb],
        layouter: &mut Layouter,
    ) -> Result<Vec<Rgb>, Unmoving> {
        if self.uncarried.is_some_and(|step| step < state) {
            return Err(Unmoving::TooLarge);
        }
        let (mut at, mut colours) = match self.carried.take() {
            Some((at, colours)) if at <= state => (at, colours),
            _ => (0, initial.to_vec()),
        };
        while at < state {
            if let Err(error) = self.ensure_provenance(reduction, at, layouter) {
                if matches!(error, Unmoving::TooLarge) {
                    self.uncarried = Some(at);
                }
                self.carried = Some((at, colours));
                return Err(error);
            }
            let provenance = find(&self.provenances, &at);
            colours = provenance
                .origins()
                .iter()
                .map(|origin| colours[origin.position.index()])
                .collect();
            at += 1;
        }
        self.carried = Some((state, colours.clone()));
        Ok(colours)
    }

    fn ensure_tree(
        &mut self,
        reduction: &SteppedTerm,
        state: u64,
        layouter: &mut Layouter,
    ) -> Result<(), Unmoving> {
        if !touch(&mut self.trees, &state) {
            let term = reduction.state(state);
            let tree = Tree::new(layouter, reduction.store(), term, self.limit)?;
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
            let arrived = match &colours.carried {
                Some(initial) => self.carried(reduction, state, initial, layouter)?,
                None => {
                    let tree = find(&self.trees, &state);
                    let previous = (state > 0).then(|| find(&self.provenances, &(state - 1)));
                    colours.arrived(tree, previous)
                }
            };
            // Carrying the colours may have built other trees since.
            self.ensure_tree(reduction, state, layouter)?;
            if moving {
                self.ensure_provenance(reduction, state, layouter)?;
                if next {
                    self.ensure_provenance(reduction, state + 1, layouter)?;
                    self.ensure_provenance(reduction, state, layouter)?;
                }
            }
            let tree = find(&self.trees, &state);
            let tween = if moving {
                let after = find(&self.trees, &(state + 1));
                let next = next.then(|| {
                    (find(&self.provenances, &(state + 1)), find(&self.trees, &(state + 2)))
                });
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
