//! A step with the cache against the same position recomputed from the whole text.

use super::*;

/// Every reduced application, in order: its component and what it cost.
#[derive(Default)]
struct Reductions(Vec<(&'static str, lambda_reduce::MachineMetrics)>);

impl Observer for Reductions {
    fn entered<C: Component>(&mut self, _: &Application, _: &Passed<'_, C>) {}

    fn finished<C: Component>(&mut self, application: &Application, _: &Output<C>) {
        if let Some(metrics) = application.reduction {
            self.0.push((application.component.name, metrics));
        }
    }
}

/// Every application reduced as its term.
fn reduce_everything(_: &ComponentIdentity) -> Stage {
    Stage::Reduce
}

#[test]
fn recomputing_a_position_makes_the_applications_of_the_cached_steps_less_the_scores_before_it() {
    // The identity the table of the cache against recomputing is built on,
    // exact in every count of every application: recomputing position p
    // from the whole text is the cached steps at 1 to p, less the final
    // normalisation and the classifier before p. Each position is reduced
    // in a session of its own, as each step of the table is.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = model(three_heads_on_one_cache(), 29);
    let tokens = [3_u32, 1, 4, 1];
    let mut forward = ModelForward::new(&weights);
    let (mut expected, mut cached) = (Vec::new(), Vec::new());
    for (position, &token) in tokens.iter().enumerate() {
        let mut staged =
            Staged::with_observer(&mut library, reduce_everything, Reductions::default(), FUEL);
        cached = forward.step_with(&mut staged, TokenId::new(token)).expect("a cached step");
        let mut step = staged.into_observer().0;
        if position + 1 < tokens.len() {
            let scores: Vec<_> =
                step.split_off(step.len() - 2).iter().map(|(name, _)| *name).collect();
            assert_eq!(scores, [Normalise::NAME, Apply::NAME]);
        }
        expected.extend(step);
    }
    let mut again = ModelForward::new(&weights);
    let (last, text) = tokens.split_last().expect("a text");
    let mut recomputing = Vec::new();
    for &token in text {
        let mut staged =
            Staged::with_observer(&mut library, reduce_everything, Reductions::default(), FUEL);
        again.advance_with(&mut staged, TokenId::new(token)).expect("a position");
        recomputing.extend(staged.into_observer().0);
    }
    let mut staged =
        Staged::with_observer(&mut library, reduce_everything, Reductions::default(), FUEL);
    let recomputed = again.step_with(&mut staged, TokenId::new(*last)).expect("the last position");
    recomputing.extend(staged.into_observer().0);
    assert_eq!(recomputed, cached);
    assert_eq!(recomputing, expected);
}

#[test]
fn the_table_of_the_cache_counts_the_applications_a_step_makes() {
    let shape = three_heads_on_one_cache();
    let weights = model(shape, 31);
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let mut forward = ModelForward::new(&weights);
    let mut staged =
        Staged::with_observer(&mut library, reduce_everything, Reductions::default(), FUEL);
    forward.step_with(&mut staged, TokenId::new(2)).expect("a step");
    let mut counted = std::collections::BTreeMap::new();
    for (name, _) in staged.into_observer().0 {
        *counted.entry(name).or_default() += 1;
    }
    assert_eq!(counted, super::super::recompute::applications(&shape));
}
