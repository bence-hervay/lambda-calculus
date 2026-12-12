use lambda_reduce::{CollectionPolicy, MachineOptions};
use lambda_term::{Index, TermId, TermStore};

use super::Generation;
use crate::components::StandardLibrary;
use crate::components::Transformer;
use crate::components::model::transformer::{
    DEMONSTRATION_SCALE, Demonstration, DemonstrationWeights, SelectionRule,
};
use crate::cost::law::{Input, Pattern};
use crate::cost::{MeasureOptions, measure_with};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::reference::Specified;
use crate::testing::{FUEL, assert_agrees, naturals};
use crate::typed::number::Binary;
use crate::typed::{Church, List, Typed};

/// The scale of the demonstrations, as the numeral a model is applied to.
const SCALE: u64 = DEMONSTRATION_SCALE as u64;

/// Every prompt of `length` tokens below 4, in counting order.
fn prompts(length: u32) -> impl Iterator<Item = Vec<Natural>> {
    (0..4_u64.pow(length)).map(move |number| {
        (0..length).rev().map(|digit| Natural::from((number >> (2 * digit)) & 3)).collect()
    })
}

/// The window after `steps` tokens have been appended to `prompt`, every
/// one the token three before it, or the last one while there are fewer
/// than three: the period model's task, one token after another.
fn periodic(prompt: &[Natural], steps: u64) -> Vec<Natural> {
    let mut sequence = prompt.to_vec();
    for _ in 0..steps {
        let next = match sequence.len() {
            0 => break,
            length @ 1..=2 => sequence[length - 1].clone(),
            length => sequence[length - 3].clone(),
        };
        sequence.push(next);
    }
    sequence[sequence.len().saturating_sub(4)..].to_vec()
}

/// `model_generate_<rule> s weights pad steps prompt` for a demonstration.
fn generated(
    library: &mut Library,
    generation: Generation,
    rule: SelectionRule,
    weights: &DemonstrationWeights,
    (pad, steps): (u64, u64),
    prompt: &[Natural],
) -> Specified<List<Binary>> {
    let store = library.store_mut();
    generation
        .generate_with_rule::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>(rule)
        .apply_to(SCALE, store)
        .apply_to(weights.clone(), store)
        .apply_to(Natural::from(pad), store)
        .apply_to(steps, store)
        .apply_to(prompt.to_vec(), store)
}

/// `λx. x x` applied to itself: a term with no normal form.
fn omega(store: &mut TermStore) -> TermId {
    let variable = store.var(Index::ZERO);
    let doubled = store.app(variable, variable);
    let self_application = store.abs(doubled);
    store.app(self_application, self_application)
}

#[test]
fn the_period_model_continues_every_prompt_under_both_rules() {
    // Every prompt up to the length of the window, as a longer one is cut
    // to its last four tokens; seven steps, which fill the window and shift
    // the prompt out of it.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let weights = Demonstration::Period.weights();
    let pad = Natural::from(0_u64);
    for rule in SelectionRule::ALL {
        for prompt in (1..=4).flat_map(prompts) {
            let expected = periodic(&prompt, 7);
            let native = weights.generate::<DEMONSTRATION_SCALE>(rule, &pad, 7, &prompt);
            assert_eq!(native, expected, "{rule}, {prompt:?}");
            let generation = components.model.generation;
            let generated = generated(&mut library, generation, rule, &weights, (0, 7), &prompt);
            assert_eq!(generated.reference(), Ok(&expected), "{rule}, {prompt:?}");
            assert_agrees(&mut library, &generated);
        }
    }
}

#[test]
fn any_number_of_steps_from_any_prompt_generates_what_the_native_loop_does() {
    // No step, one, and as many as fill and shift the window, from the
    // empty prompt, from short ones, and from prompts longer than the
    // window.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let weights = Demonstration::Period.weights();
    for length in 0..=6 {
        for prompt in prompts(length).step_by(37) {
            for steps in [0, 1, 2, 5] {
                let expected = periodic(&prompt, steps);
                let generation = components.model.generation;
                let rule = SelectionRule::Hard;
                let generated =
                    generated(&mut library, generation, rule, &weights, (0, steps), &prompt);
                assert_eq!(generated.reference(), Ok(&expected), "{prompt:?}, {steps}");
                assert_agrees(&mut library, &generated);
            }
        }
    }
}

#[test]
fn a_step_appends_the_token_chosen_at_the_last_real_position_and_keeps_four() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let weights = Demonstration::Period.weights();
    for (window, expected) in [
        (vec![], vec![]),
        (vec![2], vec![2, 2]),
        (vec![2, 1], vec![2, 1, 1]),
        (vec![2, 1, 3], vec![2, 1, 3, 2]),
        (vec![2, 1, 3, 0], vec![1, 3, 0, 1]),
        (vec![0, 0, 2, 1, 3, 0], vec![1, 3, 0, 1]),
    ] {
        let store = library.store_mut();
        let forward = components
            .model
            .transformer
            .forward_causal::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>(SelectionRule::Hard)
            .apply_to(SCALE, store);
        let stepped = components
            .model
            .generation
            .generate_step::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>()
            .apply(&forward, store)
            .apply_to(weights.clone(), store)
            .apply_to(Natural::from(0_u64), store)
            .apply_to(naturals(window.clone()), store);
        assert_eq!(stepped.reference(), Ok(&naturals(expected)), "{window:?}");
        assert_agrees(&mut library, &stepped);
    }
}

#[test]
fn the_pad_is_never_looked_at() {
    // A pad with no normal form: the padded positions are never embedded,
    // as only the output at the last real position is read.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let weights = Demonstration::Period.weights();
    for rule in SelectionRule::ALL {
        let store = library.store_mut();
        let pad = Typed::<Binary>::assume(omega(store));
        let steps = Church::encode(&5, store);
        let prompt = <List<Binary>>::encode(&naturals([3, 1]), store);
        let applied = components
            .model
            .generation
            .generate_with_rule::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>(rule)
            .apply_to(SCALE, store)
            .apply_to(weights.clone(), store)
            .term()
            .apply(pad, store)
            .apply(steps, store)
            .apply(prompt, store);
        let expected = periodic(&naturals([3, 1]), 5);
        assert_eq!(library.evaluate(applied, FUEL), Ok(expected), "{rule}");
    }
}

#[test]
fn without_the_mask_a_model_reads_the_padding() {
    // The reversal model's first position reads the last: with one real
    // token, that is the pad, unless the mask keeps the position to itself.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let weights = Demonstration::Reversal.weights();
    let transformers = components.model.transformer;
    for (pad, masked, unmasked) in [(0, [1, 1], [1, 0]), (2, [1, 1], [1, 2])] {
        let store = library.store_mut();
        let [masked_forward, unmasked_forward] = [
            transformers.forward_causal::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>(SelectionRule::Hard),
            transformers.forward::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>(SelectionRule::Hard),
        ]
        .map(|forward| forward.apply_to(SCALE, store));
        for (forward, expected) in [(masked_forward, masked), (unmasked_forward, unmasked)] {
            let store = library.store_mut();
            let generated = components
                .model
                .generation
                .generate::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>()
                .apply(&forward, store)
                .apply_to(weights.clone(), store)
                .apply_to(Natural::from(pad), store)
                .apply_to(1, store)
                .apply_to(naturals([1]), store);
            assert_eq!(generated.reference(), Ok(&naturals(expected)), "pad {pad}");
            assert_agrees(&mut library, &generated);
        }
    }
}

/// The beta-steps of a term on the machine of the laws.
fn beta_steps(library: &Library, term: TermId) -> u64 {
    let options = MeasureOptions::MACHINE_ONLY;
    let measurement = measure_with(library.store(), term, FUEL, options).expect("it terminates");
    measurement.machine.beta_steps
}

/// The most objects alive at once while a term is evaluated, on the
/// machine that collects whenever its heap has doubled.
fn peak_survivors(library: &Library, term: TermId) -> usize {
    let machine =
        MachineOptions { collection: CollectionPolicy::STRESS, ..MachineOptions::DEFAULT };
    let options = MeasureOptions { machine, ..MeasureOptions::MACHINE_ONLY };
    let measurement = measure_with(library.store(), term, FUEL, options).expect("it terminates");
    measurement.machine.peak_survivors
}

#[test]
fn a_step_of_the_loop_costs_one_step_and_about_half_a_pass() {
    // The slope of the law in the steps, against one step and one whole
    // pass of the causal model on the same full window: a step reads the
    // output at the last position only.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let generation = components.model.generation;
    let workload = super::laws::period_steps(generation);
    let [five, six] = [5, 6].map(|steps| {
        let term = workload.term(&mut library, Input { size: steps, pattern: Pattern::Ones });
        beta_steps(&library, term)
    });
    let slope = six - five;
    let weights = Demonstration::Period.weights();
    let store = library.store_mut();
    let forward = components
        .model
        .transformer
        .forward_causal::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>(SelectionRule::Hard)
        .apply_to(SCALE, store);
    let window = naturals([3, 3, 3, 3]);
    let step = generation
        .generate_step::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>()
        .apply(&forward, store)
        .apply_to(weights.clone(), store)
        .apply_to(Natural::from(0_u64), store)
        .apply_to(window.clone(), store);
    let pass = forward
        .apply_to(weights, store)
        .apply_to(std::array::from_fn(|_| window[0].clone()), store);
    let step = beta_steps(&library, step.term().term());
    let pass = beta_steps(&library, pass.term().term());
    // The step on its own also makes what the loop makes once for all
    // steps: the model applied to its scale and to its weights, with the
    // trie of its embedding. That is under a fiftieth of a step.
    assert!(
        slope <= step && 50 * (step - slope) < step,
        "a step in the loop {slope}, alone {step}"
    );
    assert!(2 * slope > pass && 3 * slope < 2 * pass, "a step {slope}, a pass {pass}");
}

#[test]
fn the_model_is_applied_to_its_weights_once_a_generation() {
    // `model_generate forward …` against `model_generate (λw t. forward w
    // t) …`: taken apart, the forward pass is applied to its weights at
    // every step and makes the trie of its embedding every time. From the
    // prompt 3 3 3 3 every step costs the same, so what the generation
    // saves grows by the same amount a step.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let generate = library.lookup("model_generate").expect("the model family is loaded");
    let forward = library.lookup("model_forward_causal_hard").expect("the model family is loaded");
    let apart =
        library.parse("λforward weights tokens. forward weights tokens").expect("it parses");
    let mut saved = Vec::new();
    for steps in [2_u64, 4, 6] {
        let store = library.store_mut();
        let scale = Church::encode(&SCALE, store).term();
        let weights = Transformer::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>::encode(
            &Demonstration::Period.weights(),
            store,
        )
        .term();
        let pad = Binary::encode(&Natural::from(0_u64), store).term();
        let count = Church::encode(&steps, store).term();
        let prompt = <List<Binary>>::encode(&naturals([3, 3, 3, 3]), store).term();
        let once = store.app(forward, scale);
        let every_step = store.app(apart, once);
        let [once, every_step] = [once, every_step]
            .map(|forward| store.app_many(generate, [forward, weights, pad, count, prompt]));
        assert_eq!(
            library.normalize(once, FUEL).map(|normal| normal.term),
            library.normalize(every_step, FUEL).map(|normal| normal.term)
        );
        saved.push(beta_steps(&library, every_step) - beta_steps(&library, once));
    }
    let [two, four, six] = saved[..] else { unreachable!("three counts") };
    assert!(two > 0 && four - two == six - four && four - two > 0, "saved {saved:?}");
}

#[test]
fn a_lazy_loop_keeps_every_window_it_has_not_read() {
    // The same steps on `loop_repeat`, which evaluates no window until the
    // last is read: every step waits on the one before, and the peak grows
    // with the steps, past what the law of the strict loop allows.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let lazily = library
        .define(
            "generate_lazily",
            "λforward weights pad steps prompt. \
             loop_repeat steps (model_generate_step forward weights pad) prompt",
        )
        .expect("it is well formed");
    let generation = components.model.generation;
    let weights = Demonstration::Period.weights();
    let peaks = [4, 16].map(|steps| {
        let store = library.store_mut();
        let forward = components
            .model
            .transformer
            .forward_causal::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>(SelectionRule::Hard)
            .apply_to(SCALE, store)
            .term()
            .term();
        let weights =
            <Transformer<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>>::encode(&weights, store).term();
        let pad = Binary::encode(&Natural::from(0_u64), store).term();
        let count = Church::encode(&steps, store).term();
        let prompt = <List<Binary>>::encode(&naturals([3, 3, 3, 3]), store).term();
        let lazy = store.app_many(lazily, [forward, weights, pad, count, prompt]);
        let strict = super::laws::period_steps(generation)
            .term(&mut library, Input { size: steps, pattern: Pattern::Ones });
        assert_eq!(
            library.evaluate(Typed::<List<Binary>>::assume(lazy), FUEL),
            Ok(naturals([3, 3, 3, 3]))
        );
        [lazy, strict].map(|term| peak_survivors(&library, term))
    });
    let [[lazy_few, strict_few], [lazy_many, strict_many]] = peaks;
    assert!(
        strict_many < strict_few + strict_few / 10,
        "the strict loop: {strict_few}, {strict_many}"
    );
    assert!(lazy_many > 2 * strict_many, "the lazy loop: {lazy_few}, {lazy_many}");
    assert!(lazy_many - lazy_few > 12 * 100, "the lazy loop: {lazy_few}, {lazy_many}");
}
