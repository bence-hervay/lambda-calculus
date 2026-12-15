//! The trees, provenances and tweens of a reduction shown in motion, kept
//! while they are in use.

use lambda_diagram::Layouter;
use lambda_term::TermTable;
use lambda_term::traversal::{Folded, tabulate};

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
    /// The latest state colours all alike were carried to.
    carried_alike: Option<u64>,
    /// The first step they could not be carried through, a state too
    /// large to follow on either side of it.
    uncarried: Option<u64>,
    /// The positions of the tree of every subterm of a state met, counted
    /// on the graph, for the states colours all alike are carried through.
    sizes: TermTable<u64>,
    /// Whether colours all alike are carried one position at a time too,
    /// as a check on the short cut.
    #[cfg(test)]
    pub(super) walks_alike: bool,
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
            carried_alike: None,
            uncarried: None,
            sizes: TermTable::new(),
            #[cfg(test)]
            walks_alike: false,
        }
    }

    /// Whether colours carried all alike are carried by counting.
    fn carries_alike(&self) -> bool {
        #[cfg(test)]
        return !self.walks_alike;
        #[cfg(not(test))]
        true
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
        if let Some(colour) = self.alike(initial) {
            self.carry_alike(reduction, state)?;
            if state == 0 {
                return Ok(initial.to_vec());
            }
            let positions = self.positions(reduction, state);
            return Ok(vec![
                colour;
                usize::try_from(positions).expect("a state that follows fits")
            ]);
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

    /// The one colour `initial` is all of, if it is, and colours all
    /// alike are carried by counting.
    fn alike(&self, initial: &[Rgb]) -> Option<Rgb> {
        let &colour = initial.first()?;
        (initial.iter().all(|&each| each == colour) && self.carries_alike()).then_some(colour)
    }

    /// Carries colours all alike to `state`: every position of a later
    /// state comes from one of the first state's, so all wear their one
    /// colour, and carrying them only has to find, as
    /// [`carried`](Self::carried) does, the first step with a state on
    /// either side too large to follow, by counting the positions of the
    /// states on the graph.
    fn carry_alike(&mut self, reduction: &SteppedTerm, state: u64) -> Result<(), Unmoving> {
        let mut at = match self.carried_alike.take() {
            Some(at) if at <= state => at,
            _ => 0,
        };
        while at < state {
            if !self.follows(reduction, at) || !self.follows(reduction, at + 1) {
                self.uncarried = Some(at);
                self.carried_alike = Some(at);
                return Err(Unmoving::TooLarge);
            }
            at += 1;
        }
        self.carried_alike = Some(state);
        Ok(())
    }

    /// The positions of the tree of `state`.
    fn positions(&mut self, reduction: &SteppedTerm, state: u64) -> u64 {
        let term = reduction.state(state);
        tabulate(reduction.store(), term, &mut self.sizes, |_, folded| match folded {
            Folded::Var(_) => 1,
            Folded::Abs(body) => body.saturating_add(1),
            Folded::App(function, argument) => function.saturating_add(argument).saturating_add(1),
        })
    }

    /// Whether the tree of `state` is small enough to be made, as
    /// [`Tree::new`] decides.
    fn follows(&mut self, reduction: &SteppedTerm, state: u64) -> bool {
        let positions = self.positions(reduction, state);
        positions <= self.limit.get() && u32::try_from(positions).is_ok()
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

    /// Whether [`tween`](Self::tween) would show `state` in motion, the
    /// step from it if `moving`, in `colours`, worked out without making
    /// the tween: whether the colours carry to it and the trees it takes
    /// are small enough to be made.
    ///
    /// # Errors
    ///
    /// Fails, with what failed, if carrying colours that are not all alike
    /// fails otherwise than on a state too large.
    pub(super) fn moves(
        &mut self,
        reduction: &SteppedTerm,
        (state, moving): (u64, bool),
        colours: &StepColours,
        layouter: &mut Layouter,
    ) -> Result<bool, String> {
        if let Some(initial) = &colours.carried {
            let carried = if self.uncarried.is_some_and(|step| step < state) {
                Err(Unmoving::TooLarge)
            } else if self.alike(initial).is_some() {
                self.carry_alike(reduction, state)
            } else {
                self.carried(reduction, state, initial, layouter).map(drop)
            };
            match carried {
                Ok(()) => {}
                Err(Unmoving::TooLarge) => return Ok(false),
                Err(Unmoving::Failed(error)) => return Err(error),
            }
        }
        Ok(self.follows(reduction, state) && (!moving || self.follows(reduction, state + 1)))
    }

    /// The tween of layer `layer` at `state`: the step from it if
    /// `moving`, or the state held still, at rest in the colours it
    /// carries, or plain.
    pub(super) fn tween(
        &mut self,
        reduction: &SteppedTerm,
        (layer, state, moving): (usize, u64, bool),
        colours: &StepColours,
        layouter: &mut Layouter,
    ) -> Result<&Tween, Unmoving> {
        let key = (layer, state, moving);
        if !touch(&mut self.tweens, &key) {
            let arrived = match &colours.carried {
                Some(initial) => self.carried(reduction, state, initial, layouter)?,
                None => {
                    self.ensure_tree(reduction, state, layouter)?;
                    vec![colours.plain; find(&self.trees, &state).places().len()]
                }
            };
            // Carrying the colours may have built other trees since.
            if moving {
                self.ensure_provenance(reduction, state, layouter)?;
            } else {
                self.ensure_tree(reduction, state, layouter)?;
            }
            let tree = find(&self.trees, &state);
            let tween = if moving {
                let after = find(&self.trees, &(state + 1));
                Tween::new((tree, after), find(&self.provenances, &state), &arrived, colours)
            } else {
                Tween::still(tree, &arrived, colours)
            };
            keep(&mut self.tweens, key, tween);
        }
        Ok(&self.tweens.last().expect("kept just now").1)
    }
}

#[cfg(test)]
mod tests {
    use lambda_diagram::Style;
    use lambda_reduce::Strategy;
    use lambda_syntax::named::parse;
    use lambda_term::TermStore;

    use super::*;
    use crate::source::StepLimit;

    /// Two to the power two on Church numerals, whose states grow and
    /// shrink.
    fn power() -> SteppedTerm {
        let mut store = TermStore::new();
        let text = "(λn. n n) (λf x. f (f x))";
        let term = parse(text, &mut store).unwrap();
        SteppedTerm::of(store, term, Strategy::NormalOrder, StepLimit::DEFAULT)
    }

    /// What carrying colours to each of `states` in turn gives: the
    /// colours, or none if a state on the way is too large, and the first
    /// step found too large.
    fn carry(
        motions: &mut Motions,
        reduction: &SteppedTerm,
        states: &[u64],
        initial: &[Rgb],
    ) -> Vec<(Option<Vec<Rgb>>, Option<u64>)> {
        let mut layouter = Layouter::new(Style::Standard);
        states
            .iter()
            .map(|&state| {
                let carried = match motions.carried(reduction, state, initial, &mut layouter) {
                    Ok(colours) => Some(colours),
                    Err(Unmoving::TooLarge) => None,
                    Err(Unmoving::Failed(error)) => panic!("{error}"),
                };
                (carried, motions.uncarried)
            })
            .collect()
    }

    #[test]
    fn colours_all_alike_are_carried_as_walking_each_step_carries_them() {
        let mut reduction = power();
        let total = reduction.total().unwrap();
        let mut counter = Motions::default();
        let positions: Vec<u64> =
            (0..=total).map(|state| counter.positions(&reduction, state)).collect();
        let largest = *positions.iter().max().unwrap();
        // Steps are walked before the largest state is met.
        assert!(positions[..2].iter().all(|&first| first < largest), "{positions:?}");
        let initial = vec![Rgb::WHITE; positions[0] as usize];
        // On, back to the start, on again, back a little, and to the end.
        let states: Vec<u64> = (0..=total).chain([0, 2]).chain(1..=total).chain([total]).collect();
        // Every state small enough, and the largest too large to follow.
        for limit in [largest, largest - 1] {
            let limit = TreeLimit::positions(limit);
            let mut walking = Motions { walks_alike: true, ..Motions::new(limit) };
            let mut counting = Motions::new(limit);
            let walked = carry(&mut walking, &reduction, &states, &initial);
            let counted = carry(&mut counting, &reduction, &states, &initial);
            assert_eq!(counted, walked, "{limit:?}");
            let too_large = walked.iter().any(|(carried, _)| carried.is_none());
            assert_eq!(too_large, limit.get() < largest, "{limit:?}");
        }
    }
}
