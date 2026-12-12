use lambda_reduce::Fuel;
use lambda_term::{Index, TermId, TermStore};

use super::native::effective_steps;
use super::{Caches, GroupWeights, KeyValueCache, KeyValues, QueryWeights, cache_rule};
use crate::components::StandardLibrary;
use crate::components::model::transformer::{
    DEMONSTRATION_SCALE, Demonstration, DemonstrationWeights, SelectionRule,
};
use crate::encoding::Encoding;
use crate::library::{Library, NormalizeError};
use crate::number::{Integer, Natural};
use crate::reference::{Sampled, Specified};
use crate::testing::{FUEL, assert_agrees};
use crate::typed::number::Binary;
use crate::typed::{Boolean, Fixed, List, Pair, Typed, Vector};

/// The scale of the demonstrations, as the numeral a model is applied to.
const SCALE: u64 = DEMONSTRATION_SCALE as u64;

/// Every prompt of `length` tokens below 4, in counting order.
fn prompts(length: u32) -> impl Iterator<Item = Vec<Natural>> {
    (0..4_u64.pow(length)).map(move |number| {
        (0..length).rev().map(|digit| Natural::from((number >> (2 * digit)) & 3)).collect()
    })
}

/// `model_generate_cached_with select s weights steps prompt` for a
/// demonstration, its rule of selection `rule`.
fn generated(
    library: &mut Library,
    caches: Caches,
    rule: SelectionRule,
    weights: &DemonstrationWeights,
    steps: u64,
    prompt: &[Natural],
) -> Specified<List<Binary>> {
    let select = cache_rule::<DEMONSTRATION_SCALE, 4>(library, rule).expect("the group is loaded");
    let store = library.store_mut();
    caches
        .generate_cached_with::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>()
        .apply(&select, store)
        .apply_to(SCALE, store)
        .apply_to(weights.clone(), store)
        .apply_to(steps, store)
        .apply_to(prompt.to_vec(), store)
}

#[test]
fn generation_with_the_cache_is_generation_without_one_while_there_are_positions() {
    // Every demonstration, both rules, prompts from none to longer than the
    // window, and steps from none to more than the positions left: the
    // window is what the generation without a cache gives after as many
    // steps as there are positions left, and one more.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let pad = Natural::from(0_u64);
    for demonstration in Demonstration::ALL {
        let weights = demonstration.weights();
        for rule in SelectionRule::ALL {
            for length in 0..=5 {
                for prompt in prompts(length).step_by(29) {
                    for steps in [0, 1, 3, 6] {
                        let read = prompt.len().min(4);
                        let cut = effective_steps(4, read, steps);
                        let expected =
                            weights.generate::<DEMONSTRATION_SCALE>(rule, &pad, cut, &prompt);
                        let caches = components.model.cache;
                        let generated =
                            generated(&mut library, caches, rule, &weights, steps, &prompt);
                        let context = format!("{demonstration}, {rule}, {prompt:?}, {steps}");
                        assert_eq!(generated.reference(), Ok(&expected), "{context}");
                        assert_agrees(&mut library, &generated);
                    }
                }
            }
        }
    }
}

#[test]
fn the_steps_past_the_last_position_change_nothing() {
    assert_eq!(effective_steps(4, 0, 9), 0);
    assert_eq!(effective_steps(4, 1, 9), 4);
    assert_eq!(effective_steps(4, 1, 2), 2);
    assert_eq!(effective_steps(4, 4, 9), 1);
}

/// What a group of query heads, or the same heads each in a group of its
/// own with copies of the key and the value, adds to `x`, as terms.
fn grouped_and_apart(
    library: &mut Library,
    caches: Caches,
    rule: SelectionRule,
    group: &GroupWeights<2, 2>,
    cache: &KeyValues<2>,
    x: [Integer; 2],
) -> [Specified<Pair<Vector<Fixed<4>, 2>, List<KeyValueCache<4, 2>>>>; 2] {
    let select = cache_rule::<4, 2>(library, rule).expect("the group is loaded");
    let apart: Vec<GroupWeights<2, 2>> = group
        .heads
        .iter()
        .map(|head| GroupWeights { heads: vec![head.clone()], ..group.clone() })
        .collect();
    let store = library.store_mut();
    let step = caches.attention_step_with::<4, 2, 2>().apply(&select, store).apply_to(4, store);
    let grouped = step.apply_to(vec![group.clone()], store).apply_to(vec![cache.clone()], store);
    let copies = vec![cache.clone(); apart.len()];
    let apart = step.apply_to(apart, store).apply_to(copies, store);
    [grouped.apply_to(x.clone(), store), apart.apply_to(x, store)]
}

#[test]
fn a_group_of_heads_is_its_heads_apart_with_copies_of_its_key_and_value() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let store = library.store_mut();
    let heads: Vec<QueryWeights<2, 2>> = <super::QueryHead<4, 2, 2>>::samples(store)
        .iter()
        .map(|head| head.reference().cloned().expect("samples have references"))
        .collect();
    let groups: Vec<GroupWeights<2, 2>> = <super::Group<4, 2, 2>>::samples(store)
        .iter()
        .map(|group| group.reference().cloned().expect("samples have references"))
        .collect();
    let caches: Vec<KeyValues<2>> = <KeyValueCache<4, 2>>::samples(store)
        .iter()
        .map(|cache| cache.reference().cloned().expect("samples have references"))
        .collect();
    let x = [Integer::from(5_i64), Integer::from(-3_i64)];
    for rule in SelectionRule::ALL {
        for group in &groups {
            let group = GroupWeights { heads: heads.clone(), ..group.clone() };
            for cache in &caches {
                let [grouped, apart] = grouped_and_apart(
                    &mut library,
                    components.model.cache,
                    rule,
                    &group,
                    cache,
                    x.clone(),
                );
                let (sum, pushed) = grouped.reference().expect("the rules do not overflow");
                let (sum_apart, pushed_apart) = apart.reference().expect("nor here");
                assert_eq!(sum, sum_apart, "{rule}, {group:?}, {cache:?}");
                assert_eq!(pushed_apart, &vec![pushed[0].clone(); heads.len()]);
                assert_agrees(&mut library, &grouped);
                assert_agrees(&mut library, &apart);
            }
        }
    }
}

/// `λx. x x` applied to itself: a term with no normal form.
fn omega(store: &mut TermStore) -> TermId {
    let variable = store.var(Index::ZERO);
    let doubled = store.app(variable, variable);
    let self_application = store.abs(doubled);
    store.app(self_application, self_application)
}

#[test]
fn a_cache_is_pushed_onto_only_once_its_new_entries_are_evaluated() {
    // A key with no normal form: the cache it is pushed onto has none
    // either, even where nothing reads the key; with a key that has one,
    // the same push is a pair.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let caches = components.model.cache;
    let store = library.store_mut();
    let empty = caches.cache_empty::<4, 2>().term().term();
    let push = caches.cache_push::<4, 2>().term().term();
    let entry = [Integer::from(1_i64), Integer::zero()];
    let entry = <Vector<Fixed<4>, 2>>::encode(&entry, store).term();
    let truth = Boolean::encode(&true, store).term();
    let ignore_second = store.abs(truth);
    let ignore = store.abs(ignore_second);
    let diverging = omega(store);
    let lazy = store.app_many(push, [empty, diverging, entry, ignore]);
    let evaluated = store.app_many(push, [empty, entry, entry, ignore]);
    let lazy = library.normalize(lazy, Fuel::steps(10_000));
    assert!(matches!(lazy, Err(NormalizeError::OutOfFuel(_))), "{lazy:?}");
    assert_eq!(library.evaluate(Typed::<Boolean>::assume(evaluated), FUEL), Ok(true));
}

/// The parts of the reversal model's step after `prompt`.
fn reversal_step(prompt: &[u64]) -> super::StepCosts {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let weights = Demonstration::Reversal.weights();
    let prompt: Vec<Natural> = prompt.iter().copied().map(Natural::from).collect();
    super::StepCosts::measure::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>(
        &mut library,
        SelectionRule::Hard,
        &weights,
        &prompt,
        FUEL,
    )
    .expect("the step is measured")
}

#[test]
fn the_parts_of_a_step_with_the_cache_add_up_to_what_it_costs_a_generation() {
    let costs = reversal_step(&[3, 1, 2]);
    let parts: i64 = costs.parts.iter().map(|cost| cost.beta_steps).sum();
    assert_eq!(u64::try_from(parts), Ok(costs.total), "the parts add up to the step");
    assert!(costs.parts.iter().all(|cost| cost.beta_steps >= 0), "{costs:?}");
    assert_eq!(costs.parts.len(), super::StepPart::ALL.len());
}

#[test]
#[should_panic(expected = "a step after at least one token, within T")]
fn a_step_is_measured_only_after_a_token_and_within_the_positions() {
    let _ = reversal_step(&[]);
}
