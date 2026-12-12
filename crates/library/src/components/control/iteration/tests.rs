use lambda_reduce::{CollectionPolicy, Fuel, MachineOptions};
use lambda_term::TermId;
use proptest::prelude::*;

use super::laws::{Parts, SIZE_ONLY};
use crate::StandardLibrary;
use crate::components::ComponentGroup;
use crate::cost::law::{Growth, Input, Law, SharingPair, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::Natural;
use crate::reference::Specified;
use crate::testing::{FUEL, agrees, assert_agrees};
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, Function, List, Pair, Typed};

/// The beta-steps of the normal form of `term`.
fn beta_steps(library: &mut Library, term: TermId) -> u64 {
    library.normalize(term, FUEL).unwrap().metrics.beta_steps
}

/// The most heap objects that survived a collection while `term` was
/// reduced, on a machine that collects from 256 objects on: the measure of
/// the memory a loop keeps.
fn peak_memory(library: &mut Library, term: TermId) -> usize {
    let often = MachineOptions {
        collection: CollectionPolicy { minimum_objects: 256, growth_factor: 2 },
        ..MachineOptions::DEFAULT
    };
    library.normalize_with(term, FUEL, often).unwrap().metrics.peak_survivors
}

/// `λn. not (binary_is_zero n)`, with its meaning.
fn not_zero(library: &mut Library) -> Specified<Function<Binary, Boolean>> {
    let term = library.parse("λn. not (binary_is_zero n)").unwrap();
    Specified::new(
        Typed::assume(term),
        crate::reference::native::unary(|number: Natural| !number.is_zero()),
    )
}

#[test]
fn a_while_loop_runs_until_its_condition_fails() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let loops = components.control.iteration;
    let numerals = components.natural.binary;
    let not_zero = not_zero(&mut library);
    for start in [0_u64, 1, 2, 7, 100, 1_000] {
        let store = library.store_mut();
        let counted = loops
            .loop_while()
            .apply(&not_zero, store)
            .apply(&numerals.predecessor(), store)
            .apply_to(start, store);
        assert_eq!(counted.reference(), Ok(&Natural::zero()));
        assert_agrees(&mut library, &counted);
    }
}

#[test]
fn every_form_of_while_ends_in_the_same_state() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let loops = components.control.iteration;
    let numerals = components.natural.binary;
    let force = components.control.force.binary();
    let not_zero = not_zero(&mut library);
    let store = library.store_mut();
    let plain = loops.loop_while().apply(&not_zero, store).apply(&numerals.halve(), store);
    let strict = loops
        .loop_while_strict()
        .apply(&force, store)
        .apply(&not_zero, store)
        .apply(&numerals.halve(), store);
    let fuelled = loops.loop_while_fuel().apply(&not_zero, store).apply(&numerals.halve(), store);
    let bound = Specified::<Church>::value(70, store);
    let bounded = loops
        .loop_bounded()
        .apply(&bound, store)
        .apply(&not_zero, store)
        .apply(&numerals.halve(), store);
    for start in [0_u64, 1, 6, u64::MAX] {
        for form in [&plain, &strict, &fuelled, &bounded] {
            let result = form.apply_to(start, library.store_mut());
            assert_eq!(result.reference(), Ok(&Natural::zero()));
            assert_agrees(&mut library, &result);
        }
    }
}

#[test]
fn a_bounded_loop_stops_at_its_bound_and_never_looks_at_the_rest_of_it() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let loops = components.control.iteration;
    let numerals = components.natural.binary;
    let always: Specified<Function<Binary, Boolean>> = Specified::new(
        Typed::assume(library.parse("λn. true").unwrap()),
        crate::reference::native::unary(|_: Natural| true),
    );
    for bound in [0_u64, 1, 5, 12] {
        let store = library.store_mut();
        let counted = loops
            .loop_bounded()
            .apply_to(bound, store)
            .apply(&always, store)
            .apply(&numerals.successor(), store)
            .apply_to(0, store);
        assert_eq!(counted.reference(), Ok(&Natural::from(bound)));
        assert_agrees(&mut library, &counted);
    }
    // A bound of three rounds and then no end: λf x. f (f (f Ω)). The
    // condition fails after two rounds, and the rest is never evaluated.
    let bound: Typed<Church> =
        Typed::assume(library.parse("λf x. f (f (f ((λy. y y) (λy. y y))))").unwrap());
    let not_zero = not_zero(&mut library);
    let store = library.store_mut();
    let two = Binary::encode(&Natural::from(2), store);
    let counted = loops
        .loop_bounded::<Binary>()
        .term()
        .apply(bound, store)
        .apply(not_zero.term(), store)
        .apply(numerals.predecessor().term(), store)
        .apply(two, store);
    assert_eq!(library.evaluate(counted, FUEL), Ok(Natural::zero()));
}

#[test]
fn a_loop_whose_condition_never_fails_runs_out_of_fuel() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let loops = components.control.iteration;
    let numerals = components.natural.binary;
    let always: Typed<Function<Binary, Boolean>> =
        Typed::assume(library.parse("λn. true").unwrap());
    let fuel = Fuel::steps(50_000);
    for form in [loops.loop_while::<Binary>().term(), loops.loop_while_fuel::<Binary>().term()] {
        let store = library.store_mut();
        let zero = Binary::encode(&Natural::zero(), store);
        let endless =
            form.apply(always, store).apply(numerals.successor().term(), store).apply(zero, store);
        let error = library.evaluate(endless, fuel).unwrap_err();
        assert_eq!(error.to_string(), "no normal form within 50000 beta-steps");
    }
}

#[test]
fn repeating_is_applying_the_numeral() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let loops = components.control.iteration;
    let church = components.natural.church;
    for count in [0_u64, 1, 2, 9] {
        let store = library.store_mut();
        // At the type of Church numerals: n successors of 4.
        let repeated = loops
            .loop_repeat::<Church>()
            .apply_to(count, store)
            .apply(&church.successor(), store)
            .apply_to(4, store);
        assert_eq!(repeated.reference(), Ok(&(count + 4)));
        assert_agrees(&mut library, &repeated);
        // And at booleans, with the force: n negations of true.
        let store = library.store_mut();
        let negated = loops
            .loop_repeat_strict::<Boolean>()
            .apply(&components.control.force.boolean(), store)
            .apply_to(count, store)
            .apply(&components.logic.boolean.not(), store)
            .apply_to(true, store);
        assert_eq!(negated.reference(), Ok(&(count % 2 == 0)));
        assert_agrees(&mut library, &negated);
    }
}

/// `λi s. binary_add (binary_double s) i`: a body whose result records
/// every index it was handed and their order, `Σ i · 2^(n − 1 − i)`.
fn in_order(library: &mut Library) -> Specified<Function<Binary, Function<Binary, Binary>>> {
    let term = library.parse("λi s. binary_add (binary_double s) i").unwrap();
    Specified::new(
        Typed::assume(term),
        crate::reference::native::binary(|index: Natural, state: Natural| (state << 1) + index),
    )
}

#[test]
fn a_range_hands_the_body_every_index_in_order() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let loops = components.control.iteration;
    let force = components.control.force.binary();
    let body = in_order(&mut library);
    for bound in (0_u64..=40).chain([63, 64, 65, 100, 255, 256]) {
        let expected =
            (0..bound).fold(Natural::zero(), |state, index| (state << 1) + Natural::from(index));
        let store = library.store_mut();
        let lazily =
            loops.loop_range().apply_to(bound, store).apply(&body, store).apply_to(0, store);
        let strictly = loops
            .loop_range_strict()
            .apply(&force, store)
            .apply_to(bound, store)
            .apply(&body, store)
            .apply_to(0, store);
        assert_eq!(lazily.reference(), Ok(&expected));
        assert_agrees(&mut library, &lazily);
        assert_agrees(&mut library, &strictly);
    }
}

#[test]
fn each_hands_the_body_every_element_in_order() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let loops = components.control.iteration;
    let forces = components.control.force;
    let cons = components.data.list.cons::<Binary>();
    let elements: Vec<Natural> = (1..=30_u64).map(Natural::from).collect();
    let mut expected = elements.clone();
    expected.reverse();
    let store = library.store_mut();
    let list_force = forces.list::<Binary>().apply(&forces.binary(), store);
    // Consing every element onto the state reverses the list.
    let lazily = loops
        .loop_each::<Binary, List<Binary>>()
        .apply_to(elements.clone(), store)
        .apply(&cons, store)
        .apply_to(Vec::<Natural>::new(), store);
    let strictly = loops
        .loop_each_strict::<Binary, List<Binary>>()
        .apply(&list_force, store)
        .apply_to(elements, store)
        .apply(&cons, store)
        .apply_to(Vec::<Natural>::new(), store);
    assert_eq!(lazily.reference(), Ok(&expected));
    assert_agrees(&mut library, &lazily);
    assert_agrees(&mut library, &strictly);
}

#[test]
fn a_strict_loop_forces_the_state_that_a_lazy_one_leaves_alone() {
    // A pair of a counter and a part that never comes: the lazy loop
    // counts and never looks at the second part, the strict loop forces it
    // and never ends.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let loops = components.control.iteration;
    let forces = components.control.force;
    let start = library.parse("pair binary_zero ((λy. y y) (λy. y y))").unwrap();
    let step = library.parse("λp. pair (binary_successor (first p)) (second p)").unwrap();
    let store = library.store_mut();
    let pair_force = forces.pair::<Binary, Binary>().apply(&forces.binary(), store);
    let pair_force = pair_force.apply(&forces.binary(), store).term();
    let three = Church::encode(&3, store);
    let start: Typed<Pair<Binary, Binary>> = Typed::assume(start);
    let step: Typed<Function<Pair<Binary, Binary>, Pair<Binary, Binary>>> = Typed::assume(step);
    let first = components.data.pair.first::<Binary, Binary>().term();
    let lazily =
        loops.loop_repeat().term().apply(three, store).apply(step, store).apply(start, store);
    let counter = first.apply(lazily, store);
    let strictly = loops
        .loop_repeat_strict()
        .term()
        .apply(pair_force, store)
        .apply(three, store)
        .apply(step, store)
        .apply(start, store);
    let strict_counter = first.apply(strictly, store);
    assert_eq!(library.evaluate(counter, FUEL), Ok(Natural::from(3)));
    assert!(library.evaluate(strict_counter, Fuel::steps(100_000)).is_err());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn strict_and_lazy_loops_compute_the_same_on_random_input(
        bound in 0_u64..200,
        elements in proptest::collection::vec(0_u64..1_000, 0..20),
        start in 0_u64..1_000,
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let loops = components.control.iteration;
        let force = components.control.force.binary();
        let add = components.natural.binary.add();
        let body = in_order(&mut library);
        let elements: Vec<Natural> = elements.into_iter().map(Natural::from).collect();
        let store = library.store_mut();
        let ranged = loops.loop_range().apply_to(bound, store).apply(&body, store);
        let ranged = ranged.apply_to(start, store);
        let ranged_strictly = loops.loop_range_strict().apply(&force, store).apply_to(bound, store);
        let ranged_strictly = ranged_strictly.apply(&body, store).apply_to(start, store);
        let summed = loops.loop_each().apply_to(elements.clone(), store).apply(&add, store);
        let summed = summed.apply_to(start, store);
        let summed_strictly = loops.loop_each_strict().apply(&force, store);
        let summed_strictly =
            summed_strictly.apply_to(elements, store).apply(&add, store).apply_to(start, store);
        prop_assert_eq!(ranged.reference(), ranged_strictly.reference());
        prop_assert_eq!(summed.reference(), summed_strictly.reference());
        agrees(&mut library, &ranged)?;
        agrees(&mut library, &ranged_strictly)?;
        agrees(&mut library, &summed)?;
        agrees(&mut library, &summed_strictly)?;
    }
}

/// The beta-steps of one round of a law's loop: the difference between
/// `k + 1` rounds and `k`, the same at every `k` the law is measured at.
fn round(library: &mut Library, workload: &Workload) -> u64 {
    let mut cost = |size| {
        let term = workload.term(library, Input { size, pattern: SIZE_ONLY[0] });
        beta_steps(library, term)
    };
    let rounds: Vec<u64> = (2..=12).map(&mut cost).collect();
    let differences: Vec<u64> = rounds.windows(2).map(|pair| pair[1] - pair[0]).collect();
    assert!(differences.windows(2).all(|pair| pair[0] == pair[1]), "{rounds:?}");
    differences[0]
}

#[test]
fn a_round_costs_what_its_parts_cost_and_two_beta_steps_for_the_loop() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    // The laws of the work of a round; those of memory come after them.
    let laws: Vec<Growth> = components
        .control
        .iteration
        .laws()
        .iter()
        .filter_map(Law::growth)
        .filter(|law| law.unit == Unit::BetaSteps)
        .cloned()
        .collect();
    let parts = Parts::new(library.store_mut());
    let store = library.store_mut();
    let list = <List<Boolean>>::encode(&vec![true, false], store).term();
    let truth = parts.truth;
    // What the parts of a round cost on their own: the condition with the
    // choice it makes, the body, and the forces.
    let alone = |library: &mut Library, function: TermId, arguments: &[TermId]| {
        let term = library.store_mut().app_many(function, arguments.iter().copied());
        beta_steps(library, term)
    };
    let condition = alone(&mut library, parts.nonempty, &[list, parts.falsity, truth]);
    let rest = alone(&mut library, parts.rest, &[list]);
    let not = alone(&mut library, parts.not, &[truth]);
    let keep = alone(&mut library, parts.keep, &[truth, truth]);
    let force_nothing = alone(&mut library, parts.force_nothing, &[truth, truth]);
    let force_boolean = alone(&mut library, parts.force_boolean, &[truth, truth]);
    assert_eq!((condition, rest, not, keep), (7, 5, 3, 2));
    assert_eq!((force_nothing, force_boolean), (2, 4));
    // Taking a list cell apart: two handlers and two fields.
    let cell = 4;
    let own = [
        ("loop_while ", condition + rest),
        ("loop_while_strict ", force_nothing + condition + rest),
        ("loop_bounded ", condition + rest),
        ("loop_repeat ", not),
        ("loop_repeat_strict ", force_boolean + not),
        ("loop_each ", cell + keep),
        ("loop_each_strict ", force_boolean + cell + keep),
    ];
    // The loop's own: two beta-steps a round for a loop that goes round by
    // applying itself to itself or is handed the rest of a numeral, none
    // for the numeral itself, and three for a walk over a list, which
    // passes the rest of the list besides the state.
    let overhead = [2, 2, 2, 0, 2, 3, 3];
    assert_eq!(laws.len(), own.len());
    for ((law, (name, own)), overhead) in laws.iter().zip(own).zip(overhead) {
        assert!(law.name.starts_with(name), "{} is not the law of {name}", law.name);
        assert_eq!(round(&mut library, &law.workload), own + overhead, "{}", law.name);
    }
}

#[test]
fn a_range_costs_two_beta_steps_an_index_and_a_few_a_bit_of_its_bound() {
    // With a body of two beta-steps that never looks at its index, the
    // cost is 4n + 9 (bits − 1) − 2 (ones − 1) + 19 exactly: the body and
    // two beta-steps for every index, and a few for every level of the
    // walk over the bits of the bound.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let range = components.control.iteration.loop_range::<Boolean>().term().term();
    let parts = Parts::new(library.store_mut());
    for bound in 1_u64..=130 {
        let store = library.store_mut();
        let number = Binary::encode(&Natural::from(bound), store).term();
        let term = store.app_many(range, [number, parts.keep, parts.truth]);
        let cost = beta_steps(&mut library, term);
        let bits = u64::from(64 - bound.leading_zeros());
        let base = 4 * bound;
        assert!(base < cost && cost <= base + 10 * bits + 20, "{bound}: {cost}");
    }
}

#[test]
fn the_fuel_costs_a_start_and_a_carry_of_a_binary_counter_a_round() {
    // loop_while_fuel is loop_while and the numeral 2^64 as its bound,
    // which costs the same start every time and then a beta-step for each
    // carry of a binary counter: k − (ones in k) after k rounds.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let loops = components.control.iteration;
    let plain = loops.loop_while::<List<Boolean>>().term().term();
    let fuelled = loops.loop_while_fuel::<List<Boolean>>().term().term();
    let parts = Parts::new(library.store_mut());
    let mut starts = Vec::new();
    for rounds in 1_u64..=70 {
        let store = library.store_mut();
        let list = <List<Boolean>>::encode(&vec![true; rounds as usize], store).term();
        let plain = store.app_many(plain, [parts.nonempty, parts.rest, list]);
        let fuelled = store.app_many(fuelled, [parts.nonempty, parts.rest, list]);
        let carries = rounds - u64::from(rounds.count_ones());
        let extra = beta_steps(&mut library, fuelled) - beta_steps(&mut library, plain);
        starts.push(extra - carries);
    }
    assert!(starts.iter().all(|start| *start == starts[0]), "{starts:?}");
    assert!(starts[0] <= 256, "the start costs {}", starts[0]);
}

#[test]
fn a_loop_goes_round_by_applying_itself_to_itself_rather_than_by_fix() {
    // Curry's fix is unfolded afresh every round of a loop, two beta-steps
    // and one for every argument passed round; applying the loop to itself
    // costs one, and the condition and the body stay outside. The day the
    // machine ties the knot of a fix once, the two forms meet.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let fixed = library
        .parse("fix (λself condition body state. condition state (self condition body (body state)) state)")
        .unwrap();
    let applied = components.control.iteration.loop_while::<List<Boolean>>().term().term();
    let around = |loop_term: TermId| {
        Workload::new(move |library, input| {
            let parts = Parts::new(library.store_mut());
            let store = library.store_mut();
            let list = <List<Boolean>>::encode(&input.bits(), store).term();
            store.app_many(loop_term, [parts.nonempty, parts.rest, list])
        })
    };
    let pair = SharingPair {
        rule: "a loop applies itself to itself instead of unfolding fix".into(),
        unshared: around(fixed),
        shared: around(applied),
        input: Input { size: 24, pattern: SIZE_ONLY[0] },
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        at_least_percent: 115,
    };
    let gap = pair.check(&mut library, FUEL).unwrap();
    assert!(gap.unshared - gap.shared >= 3 * 24, "three beta-steps a round: {gap:?}");
}

/// The memory of a lazy and of a strict loop over the same rounds, at a
/// small and at a large number of them: `make(rounds, strict)` builds the
/// term.
fn memory(
    library: &mut Library,
    mut make: impl FnMut(&mut Library, u64, bool) -> TermId,
) -> [[usize; 2]; 2] {
    [false, true].map(|strict| {
        [500, 4_000].map(|rounds| {
            let term = make(library, rounds, strict);
            peak_memory(library, term)
        })
    })
}

/// Checks that the lazy loop keeps memory for every round, and that the
/// strict one keeps no more at eight times the rounds than
/// `per_bit` objects for each of the three bits more that the number of
/// rounds has: the bits of a state that counts the rounds, and for a range
/// the levels of its walk over the bits of the bound.
#[track_caller]
fn assert_flat_only_when_strict(name: &str, per_bit: usize, [lazily, strictly]: [[usize; 2]; 2]) {
    assert!(lazily[1] >= 2_000 && lazily[1] >= 4 * lazily[0], "{name} lazily: {lazily:?}");
    let grown = strictly[1].saturating_sub(strictly[0]);
    assert!(strictly[1] <= 600 && grown <= 3 * per_bit, "{name} strictly: {strictly:?}");
}

#[test]
fn a_strict_loop_keeps_its_memory_flat_and_a_lazy_one_does_not() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let loops = components.control.iteration;
    let forces = components.control.force;
    let force = forces.binary().term().term();
    let pair_force = {
        let store = library.store_mut();
        let pair = forces.pair::<Binary, Binary>().apply(&forces.binary(), store);
        pair.apply(&forces.binary(), store).term().term()
    };
    let successor = components.natural.binary.successor().term().term();
    let add = components.natural.binary.add().term().term();
    let zero = |library: &mut Library| Binary::encode(&Natural::zero(), library.store_mut()).term();

    // A counter incremented n times and read at the end.
    let repeat = memory(&mut library, |library, rounds, strict| {
        let count = Church::encode(&rounds, library.store_mut()).term();
        let zero = zero(library);
        let store = library.store_mut();
        if strict {
            let repeat = loops.loop_repeat_strict::<Binary>().term().term();
            store.app_many(repeat, [force, count, successor, zero])
        } else {
            let repeat = loops.loop_repeat::<Binary>().term().term();
            store.app_many(repeat, [count, successor, zero])
        }
    });
    assert_flat_only_when_strict("loop_repeat", 10, repeat);

    // A countdown that the condition reads, beside a sum that only the
    // end reads.
    let condition = library.parse("λp. not (binary_is_zero (first p))").unwrap();
    let step = library
        .parse("λp. pair (binary_predecessor (first p)) (binary_successor (second p))")
        .unwrap();
    let pair = components.data.pair.pair::<Binary, Binary>().term().term();
    let while_memory = memory(&mut library, |library, rounds, strict| {
        let count = Binary::encode(&Natural::from(rounds), library.store_mut()).term();
        let zero = zero(library);
        let store = library.store_mut();
        let start = store.app_many(pair, [count, zero]);
        if strict {
            let loop_term = loops.loop_while_strict::<Pair<Binary, Binary>>().term().term();
            store.app_many(loop_term, [pair_force, condition, step, start])
        } else {
            let loop_term = loops.loop_while::<Pair<Binary, Binary>>().term().term();
            store.app_many(loop_term, [condition, step, start])
        }
    });
    // Two numerals in the state, so twice the objects a bit.
    assert_flat_only_when_strict("loop_while", 20, while_memory);

    // The sum of the indices below n.
    let range = memory(&mut library, |library, rounds, strict| {
        let bound = Binary::encode(&Natural::from(rounds), library.store_mut()).term();
        let zero = zero(library);
        let store = library.store_mut();
        if strict {
            let range = loops.loop_range_strict::<Binary>().term().term();
            store.app_many(range, [force, bound, add, zero])
        } else {
            let range = loops.loop_range::<Binary>().term().term();
            store.app_many(range, [bound, add, zero])
        }
    });
    assert_flat_only_when_strict("loop_range", 60, range);

    // The sum of a list of ones that is made as the loop walks it: a list
    // written out in the term is part of the input, and the machine keeps
    // every cell of it that it has met.
    let cons = components.data.list.cons::<Binary>().term().term();
    let nil = components.data.list.nil::<Binary>().term().term();
    let repeat = loops.loop_repeat::<List<Binary>>().term().term();
    let each = memory(&mut library, |library, rounds, strict| {
        let count = Church::encode(&rounds, library.store_mut()).term();
        let one = Binary::encode(&Natural::one(), library.store_mut()).term();
        let zero = zero(library);
        let store = library.store_mut();
        let prepend = store.app(cons, one);
        let list = store.app_many(repeat, [count, prepend, nil]);
        if strict {
            let each = loops.loop_each_strict::<Binary, Binary>().term().term();
            store.app_many(each, [force, list, add, zero])
        } else {
            let each = loops.loop_each::<Binary, Binary>().term().term();
            store.app_many(each, [list, add, zero])
        }
    });
    assert_flat_only_when_strict("loop_each", 10, each);
}
