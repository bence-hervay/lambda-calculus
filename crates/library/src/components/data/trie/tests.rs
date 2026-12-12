//! Tests of the trie group.

use std::collections::BTreeMap;

use lambda_reduce::MachineOptions;
use lambda_term::TermId;
use proptest::prelude::*;

use super::laws::{COLLECTING, LOOP_KEY, forced_writes};
use crate::StandardLibrary;
use crate::components::control::state::as_statement;
use crate::components::data::vector::tests::beta_steps;
use crate::cost::{MeasureOptions, measure_with};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::number::{Integer, Natural};
use crate::reference::{Checkable, Sampled, Specified};
use crate::testing::{FUEL, assert_agrees};
use crate::typed::number::Binary;
use crate::typed::{Bits, Boolean, Church, List, Matrix, Signed, Trie, Typed, Vector};

/// The binary numeral `value`.
fn numeral(library: &mut Library, value: u64) -> Specified<Binary> {
    Specified::value(Natural::from(value), library.store_mut())
}

/// The value at `key` in `trie`, evaluated, after checking that the term
/// agrees with the reference.
fn read<A: Encoding>(
    library: &mut Library,
    get: &Specified<crate::typed::Function2<Binary, Trie<A>, A>>,
    key: u64,
    trie: &Specified<Trie<A>>,
) -> A::Value {
    let key = numeral(library, key);
    let store = library.store_mut();
    let value = get.apply(&key, store).apply(trie, store);
    assert_agrees(library, &value);
    library.evaluate(value.term(), FUEL).unwrap()
}

#[test]
fn a_lookup_past_the_end_of_a_list_gives_the_default() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let tries = components.data.trie;
    let get = tries.get::<Binary>();
    for length in 0..=9_u64 {
        let entries: Vec<Natural> = (0..length).map(|key| Natural::from(10 + key)).collect();
        let default = numeral(&mut library, 7);
        let store = library.store_mut();
        let list = Specified::<List<Binary>>::value(entries.clone(), store);
        let trie = tries.from_list().apply(&default, store).apply(&list, store);
        for key in (0..=2 * length + 3).chain([1 << 20, (1 << 40) + 1]) {
            let expected = usize::try_from(key)
                .ok()
                .and_then(|position| entries.get(position))
                .cloned()
                .unwrap_or_else(|| Natural::from(7_u64));
            assert_eq!(
                read(&mut library, &get, key, &trie),
                expected,
                "{length} entries, key {key}"
            );
        }
    }
}

#[test]
fn a_key_that_ends_in_zero_bits_reads_the_default_even_where_its_number_was_written() {
    // No numeral ends in a zero bit, and the places such a key reaches are
    // the zero subtries' own roots, which hold the default.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let tries = components.data.trie;
    let store = library.store_mut();
    let list = Specified::<List<Church>>::value(vec![10, 11, 12, 13, 14, 15], store);
    let made = tries.from_list().apply_to(7, store).apply(&list, store);
    let one = Specified::<Binary>::value(Natural::from(1_u64), store);
    let written = tries.set().apply(&one, store).apply_to(99, store).apply(&made, store);
    let get = tries.get::<Church>().term();
    for bits in [&[false][..], &[true, false], &[false, true, false], &[true, true, false, false]] {
        let key = Bits::encode(&bits.to_vec(), library.store_mut());
        for trie in [&made, &written] {
            let store = library.store_mut();
            let applied = store.app_many(get.term(), [key.term(), trie.term().term()]);
            let value = library.evaluate(Typed::<Church>::assume(applied), FUEL).unwrap();
            assert_eq!(value, 7, "{bits:?}");
        }
    }
}

#[test]
fn a_table_of_rows_is_read_at_the_position_an_argmax_finds() {
    // The rows of an embedding table, looked up by the position of the
    // greatest entry of a vector of scores: computed, and read in the trie.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let tries = components.data.trie;
    let argmax = components.data.vector.integer_argmax::<4>();
    let integers = |values: [i64; 2]| values.map(Integer::from);
    let rows = [[1, -1], [2, -2], [3, -3]].map(integers);
    let store = library.store_mut();
    let table = Specified::<Matrix<Signed, 3, 2>>::value(rows.clone(), store);
    let zero_row = Specified::<Vector<Signed, 2>>::value(integers([0, 0]), store);
    let table = tries.from_rows().apply(&zero_row, store).apply(&table, store);
    let get = tries.get::<Vector<Signed, 2>>();
    for (scores, expected) in [
        ([5, -1, 0, 2], rows[0].clone()),
        ([-3, 4, 4, 1], rows[1].clone()),
        ([0, 0, 9, 9], rows[2].clone()),
        ([0, 1, 2, 3], integers([0, 0])),
    ] {
        let store = library.store_mut();
        let scores = Specified::<Vector<Signed, 4>>::value(scores.map(Integer::from), store);
        let position = argmax.apply(&scores, store);
        let row = get.apply(&position, store).apply(&table, store);
        assert_eq!(row.reference(), Ok(&expected));
        assert_agrees(&mut library, &row);
    }
}

#[test]
fn a_trie_reads_back_as_the_list_it_was_made_from_and_the_default_after_it() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let tries = components.data.trie;
    for count in [0, 3, 5, 9] {
        let store = library.store_mut();
        let list = Specified::<List<Church>>::value(vec![4, 0, 6, 2, 8], store);
        let trie = tries.from_list().apply_to(1, store).apply(&list, store);
        let listed = tries.to_list().apply_to(count, store).apply(&trie, store);
        let expected: Vec<u64> =
            [4, 0, 6, 2, 8, 1, 1, 1, 1].into_iter().take(count as usize).collect();
        assert_eq!(listed.reference(), Ok(&expected));
        assert_agrees(&mut library, &listed);
    }
}

#[test]
fn writes_are_statements_on_tries_and_run_in_sequence() {
    // `trie_set key value` has the shape of a statement, and the
    // statements of the control family put such writes in order.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let tries = components.data.trie;
    let sequence = components.control.state.sequence::<Trie<Church>>();
    let store = library.store_mut();
    let write = |key: u64, value: u64, store: &mut lambda_term::TermStore| {
        let key = Specified::<Binary>::value(Natural::from(key), store);
        as_statement(&tries.set().apply(&key, store).apply_to(value, store))
    };
    let [first, second, third] = [write(3, 30, store), write(5, 50, store), write(3, 33, store)];
    let program = sequence.apply(&first, store).apply(&second, store);
    let program = sequence.apply(&program, store).apply(&third, store);
    let start = tries.constant().apply_to(0, store);
    let end = program.representation().apply(&start, store);
    let get = tries.get::<Church>();
    for (key, expected) in [(3, 33), (5, 50), (4, 0)] {
        assert_eq!(read(&mut library, &get, key, &end), expected);
    }
}

#[test]
fn the_samples_of_a_trie_mean_what_they_say() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let church = <Trie<Church>>::samples(library.store_mut());
    let booleans = <Trie<Boolean>>::samples(library.store_mut());
    let rows = <Trie<Vector<Binary, 2>>>::samples(library.store_mut());
    assert_eq!([church.len(), booleans.len(), rows.len()], [2, 2, 2]);
    for sample in &church {
        assert_eq!(<Trie<Church>>::check(sample, &mut library, FUEL).unwrap(), 8);
    }
    for sample in &booleans {
        assert_eq!(<Trie<Boolean>>::check(sample, &mut library, FUEL).unwrap(), 8);
    }
    for sample in &rows {
        assert_eq!(<Trie<Vector<Binary, 2>>>::check(sample, &mut library, FUEL).unwrap(), 8);
    }
}

/// The beta-steps of `get key (λtrie. …)` reading `key` once, and twice
/// with the second read chosen by the first: the difference is the second
/// read, on a path the first has built, and three steps for the choice.
fn second_read(library: &mut Library, trie: TermId, key: u64) -> u64 {
    let key = numeral(library, key).term().term();
    let once = library.parse("λtrie key. trie_get key trie").unwrap();
    let twice =
        library.parse("λtrie key. (λt. trie_get key t (trie_get key t) false) trie").unwrap();
    let store = library.store_mut();
    let [once, twice] = [once, twice].map(|function| store.app_many(function, [trie, key]));
    beta_steps(library, twice) - beta_steps(library, once) - 3
}

#[test]
fn reading_a_key_costs_six_beta_steps_and_four_a_bit_once_its_path_is_built() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let constant = library.parse("trie_constant true").unwrap();
    for bits in 1..=16_u32 {
        for key in [(1 << bits) - 1, 1 << (bits - 1)] {
            assert_eq!(second_read(&mut library, constant, key), 6 + 4 * u64::from(bits));
        }
    }
    // The last of 64 entries: six bits, thirty beta-steps.
    let table = <List<Boolean>>::encode(&vec![true; 64], library.store_mut()).term();
    let made = library.parse("trie_from_list false").unwrap();
    let made = library.store_mut().app(made, table);
    assert_eq!(second_read(&mut library, made, 63), 30);
}

#[test]
fn a_lazy_write_is_built_where_a_lookup_goes_and_a_strict_one_down_to_its_key() {
    // The key written is all ones and the key read differs in the lowest
    // bit. Over the read alone, a lazy write costs the same at every
    // length, as it builds the root and no more; a strict one builds its
    // whole way, at fourteen beta-steps a bit.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let mut costs = |write: &str| -> Vec<u64> {
        (2..=12_u32)
            .map(|bits| {
                let written = numeral(&mut library, (1 << bits) - 1).term().term();
                let read = numeral(&mut library, (1 << bits) - 2).term().term();
                let [alone, after] = [
                    "λk j. trie_get j (trie_constant true)".to_owned(),
                    format!("λk j. trie_get j ({write} k false (trie_constant true))"),
                ]
                .map(|text| {
                    let function = library.parse(&text).unwrap();
                    let applied = library.store_mut().app_many(function, [written, read]);
                    beta_steps(&library, applied)
                });
                after - alone
            })
            .collect()
    };
    let lazy = costs("trie_set");
    let strict = costs("trie_set_strict");
    assert!(lazy.iter().all(|&cost| cost == lazy[0]), "{lazy:?}");
    let growth: Vec<u64> = strict.windows(2).map(|pair| pair[1] - pair[0]).collect();
    assert!(growth.iter().all(|&step| step == 14), "{strict:?}");
}

#[test]
fn lazy_writes_in_a_forced_loop_keep_objects_each_and_strict_writes_keep_none() {
    // Measured: about 16 objects a lazy write with closed subterms shared,
    // about 22 without; the same 247 or 243 objects however many strict
    // writes there were. The strict writes are a law of the group; the
    // lazy ones are not, because no band holds both 16 and 22 objects a
    // write and stays below half as much again as the default machine's
    // count, so the test holds them between bounds instead.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let tries = components.data.trie;
    let [force, set, set_strict] = [
        tries.force::<Boolean>().term().term(),
        tries.set::<Boolean>().term().term(),
        tries.set_strict::<Boolean>().term().term(),
    ];
    let get = tries.get::<Boolean>().term().term();
    let constant = tries.constant::<Boolean>().term().term();
    let mut peak = |write: TermId, writes: u64, machine: MachineOptions| {
        let store = library.store_mut();
        let truth = Boolean::encode(&true, store).term();
        let falsity = Boolean::encode(&false, store).term();
        let key = Binary::encode(&Natural::from(LOOP_KEY), store).term();
        let count = Church::encode(&writes, store).term();
        let start = store.app(constant, truth);
        let loop_term = forced_writes(store, [force, write, key, falsity, start], count);
        let term = store.app_many(get, [key, loop_term]);
        let options = MeasureOptions { machine, ..MeasureOptions::MACHINE_ONLY };
        measure_with(library.store(), term, FUEL, options).unwrap().machine.peak_survivors
    };
    for share_closed_subterms in [true, false] {
        let machine = MachineOptions { share_closed_subterms, ..COLLECTING };
        let [few, many] = [128, 1024].map(|writes| peak(set, writes, machine));
        let per_write = (many - few) / (1024 - 128);
        assert!((10..=30).contains(&per_write), "{few} and {many} objects");
        let [few, many] = [128, 1024].map(|writes| peak(set_strict, writes, machine));
        assert_eq!(few, many);
        assert!(few < 400, "{few} objects");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn writes_and_lookups_agree_with_a_map(
        entries in proptest::collection::vec(0_u64..50, 0..12),
        writes in proptest::collection::vec((0_u64..40, 0_u64..50, any::<bool>()), 0..8),
        keys in proptest::collection::vec(0_u64..48, 1..6),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let tries = components.data.trie;
        let store = library.store_mut();
        let list = Specified::<List<Church>>::value(entries.clone(), store);
        let mut trie = tries.from_list().apply_to(99, store).apply(&list, store);
        let mut model: BTreeMap<u64, u64> =
            entries.iter().enumerate().map(|(key, &value)| (key as u64, value)).collect();
        for &(key, value, strict) in &writes {
            let write = if strict { tries.set_strict() } else { tries.set() };
            let key_term = Specified::<Binary>::value(Natural::from(key), store);
            trie = write.apply(&key_term, store).apply_to(value, store).apply(&trie, store);
            model.insert(key, value);
        }
        let get = tries.get::<Church>();
        for key in keys {
            let expected = model.get(&key).copied().unwrap_or(99);
            prop_assert_eq!(read(&mut library, &get, key, &trie), expected);
        }
    }
}
