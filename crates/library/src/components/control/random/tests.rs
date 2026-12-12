use lambda_reduce::Fuel;

use super::{MinimalStandard, Randoms};
use crate::StandardLibrary;
use crate::library::Library;
use crate::number::Natural;
use crate::testing::FUEL;
use crate::typed::number::Binary;
use crate::typed::{Church, Pair, Typed};

/// What `std::minstd_rand` draws first from its default seed, 1, as the
/// GNU C++ library draws it.
const FIRST: [u64; 5] = [48_271, 182_605_794, 1_291_394_886, 1_914_720_637, 2_078_669_041];

/// The 10 000th number a default-constructed `std::minstd_rand` draws,
/// which the C++ standard requires ([rand.predef]).
const TEN_THOUSANDTH: u64 = 399_268_537;

#[test]
fn the_reference_draws_what_the_cpp_standard_requires() {
    let mut generator = MinimalStandard::seeded(&Natural::one());
    let first: Vec<Natural> = (0..FIRST.len()).map(|_| generator.step().clone()).collect();
    assert_eq!(first, FIRST.map(Natural::from));
    for _ in FIRST.len()..9_999 {
        generator.step();
    }
    assert_eq!(generator.step(), &Natural::from(TEN_THOUSANDTH));
}

#[test]
fn a_seed_is_taken_modulo_the_modulus_and_a_multiple_of_it_starts_at_one() {
    let state = |seed: u64| MinimalStandard::seeded(&Natural::from(seed)).state;
    let modulus = MinimalStandard::MODULUS;
    assert_eq!(state(0), Natural::one());
    assert_eq!(state(modulus), Natural::one());
    assert_eq!(state(modulus + 5), Natural::from(5_u64));
    assert_eq!(state(1 << 40), Natural::from((1_u64 << 40) % modulus));
}

/// `random_next` applied `count` times to the state 1, by a strict loop.
fn drawn_as_a_term(library: &mut Library, randoms: &Randoms, count: u64) -> Natural {
    let next = randoms.next().term().term();
    let repeat = library.lookup("loop_repeat_strict").expect("defined");
    let force = library.lookup("force_binary").expect("defined");
    let rounds = library.encode::<Church>(&count).term();
    let one = library.encode::<Binary>(&Natural::one()).term();
    let term = library.store_mut().app_many(repeat, [force, rounds, next, one]);
    // About three thousand beta-steps a draw.
    let fuel = Fuel::steps(count.saturating_mul(4_000).max(FUEL.get()));
    library.evaluate::<Binary>(Typed::assume(term), fuel).expect("the loop ends")
}

#[test]
fn the_term_draws_what_the_cpp_standard_requires() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let randoms = components.control.random;
    for (count, expected) in (1..).zip(FIRST) {
        assert_eq!(drawn_as_a_term(&mut library, &randoms, count), Natural::from(expected));
    }
    assert_eq!(drawn_as_a_term(&mut library, &randoms, 10_000), Natural::from(TEN_THOUSANDTH));
}

/// `random_bits width state` as a term, evaluated.
fn bits_as_a_term(
    library: &mut Library,
    randoms: &Randoms,
    width: u64,
    state: u64,
) -> (Natural, Natural) {
    let width = library.encode::<Church>(&width);
    let state = library.encode::<Binary>(&Natural::from(state));
    let store = library.store_mut();
    let applied: Typed<Pair<Binary, Binary>> =
        randoms.bits().term().apply(width, store).apply(state, store);
    library.evaluate(applied, FUEL).expect("a draw ends")
}

#[test]
fn a_draw_in_the_top_run_is_drawn_again() {
    let redrawn = super::redrawn();
    let mut generator = MinimalStandard { state: Natural::from(redrawn) };
    let twice = {
        let mut ahead = generator.clone();
        ahead.step();
        ahead.step().clone()
    };
    let number = generator.bits(24);
    assert_eq!(generator.state, twice);
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let randoms = components.control.random;
    assert_eq!(bits_as_a_term(&mut library, &randoms, 24, redrawn), (number, twice));
}

#[test]
fn a_number_takes_a_draw_for_every_24_bits_and_none_for_no_bits() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let randoms = components.control.random;
    for (width, draws) in [(0, 0), (1, 1), (24, 1), (25, 2), (48, 2), (49, 3)] {
        let mut generator = MinimalStandard::seeded(&Natural::one());
        let number = generator.bits(width);
        assert!(number.bit_length() <= width, "{number} has more than {width} bits");
        let mut stepped = MinimalStandard::seeded(&Natural::one());
        for _ in 0..draws {
            stepped.step();
        }
        assert_eq!(generator.state, stepped.state, "{width} bits");
        assert_eq!(bits_as_a_term(&mut library, &randoms, width, 1), (number, generator.state));
    }
}

#[test]
fn every_value_of_a_few_bits_comes_up_about_as_often_as_every_other() {
    // 4 096 numbers of 3 bits: each of the eight values about 512 times,
    // within the spread of a fair draw.
    let mut generator = MinimalStandard::seeded(&Natural::from(2026_u64));
    let mut counts = [0_u32; 8];
    for _ in 0..4_096 {
        let value = u64::try_from(&generator.bits(3)).expect("three bits");
        counts[usize::try_from(value).expect("below eight")] += 1;
    }
    assert!(counts.iter().all(|&count| (440..=584).contains(&count)), "{counts:?}");
}
