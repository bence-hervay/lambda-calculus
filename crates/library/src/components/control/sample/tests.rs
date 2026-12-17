//! Tables made for a temperature, their terms, and draws natively and as
//! terms.

use lambda_reduce::Fuel;
use lambda_term::NodeLimit;
use lambda_term::random::Xorshift;

use super::*;
use crate::StandardLibrary;
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::library::Library;
use crate::reference::Specified;

/// The fuel of a draw over a few dozen logits.
const FUEL: Fuel = Fuel::steps(2_000_000);

/// Logits that look like a model's: most a few nats around zero, a few
/// higher, at 8 bits after the point, from a fixed xorshift.
fn logits(count: usize, seed: u64) -> Vec<Integer> {
    let mut draws = Xorshift::new(seed | 1);
    (0..count)
        .map(|_| {
            let state = draws.next_u64();
            let spread = (state % 2_000) as i64 - 1_000;
            let lift = if state.is_multiple_of(7) { 2_500 } else { 0 };
            Integer::from(spread + lift)
        })
        .collect()
}

/// The table at `temperature` with the default widths.
fn table(temperature: f64) -> SamplingTable {
    let options = TableOptions { temperature, ..TableOptions::DEFAULT };
    SamplingTable::exponential(options, LengthLimit::DEFAULT).unwrap()
}

/// `sample_logits` applied to the term of `table`, `logits` and `state`,
/// evaluated.
fn drawn_as_term(
    library: &mut Library,
    samples: &Samples,
    table: &SamplingTable,
    logits: &[Integer],
    state: u64,
) -> Drawn {
    let store = library.store_mut();
    let term = table.term(store, DEFAULT_NODE_LIMIT).unwrap();
    let drawn = samples
        .logits()
        .apply(&term, store)
        .apply_to(logits.to_vec(), store)
        .apply_to(Natural::from(state), store);
    let (index, state) = library.evaluate(drawn.term(), FUEL).unwrap();
    Drawn { index, state }
}

#[test]
fn a_table_holds_the_weights_of_its_temperature_down_to_the_first_zero() {
    let table = table(1.0);
    let entries = table.entries();
    assert_eq!(entries[0], 1 << 15);
    // e^(−256 / 256) of 2^15, rounded.
    assert_eq!(entries[256], 12_055);
    assert!(entries.windows(2).all(|pair| pair[0] >= pair[1]));
    assert_eq!(*entries.last().unwrap(), 1);
    // The weight falls below a half (P + 1) · ln 2 nats below the greatest.
    let reach = 256.0 * 16.0 * std::f64::consts::LN_2;
    assert!((entries.len() as f64 - reach).abs() < 2.0, "{} against {reach}", entries.len());
    assert_eq!(table.get(&Natural::from(entries.len() as u64)), 0);
    assert_eq!(table.get(&(Natural::one() << 80)), 0);
    // Half the temperature, half the reach.
    let colder = self::table(0.5);
    assert!((colder.entries().len() as f64 - reach / 2.0).abs() < 2.0);
    assert_eq!(colder.entries()[128], 12_055);
}

#[test]
fn a_table_out_of_its_range_or_over_its_limit_is_refused() {
    let refused = |options| SamplingTable::exponential(options, LengthLimit::DEFAULT).unwrap_err();
    for temperature in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let options = TableOptions { temperature, ..TableOptions::DEFAULT };
        assert!(matches!(refused(options), TableError::Temperature { .. }), "{temperature}");
    }
    let error = refused(TableOptions { temperature: -2.0, ..TableOptions::DEFAULT });
    assert_eq!(error.to_string(), "the temperature -2 is not a finite number above zero");
    let error = refused(TableOptions { logits: 33, ..TableOptions::DEFAULT });
    assert_eq!(error, TableError::Logits { given: 33 });
    assert_eq!(
        error.to_string(),
        "logits with 33 bits after the point, more than the 32 a table reads"
    );
    let error = refused(TableOptions { power: 32, ..TableOptions::DEFAULT });
    assert_eq!(error.to_string(), "weights of 32 bits, more than the 31 a table holds");
    let length = table(1.0).entries().len();
    let error = SamplingTable::exponential(TableOptions::DEFAULT, LengthLimit::entries(length))
        .unwrap_err();
    let TableError::TooLong { entries, .. } = error else { panic!("{error:?}") };
    assert!(entries > length as u64 && entries <= length as u64 + 2, "{entries}");
    assert_eq!(
        error.to_string(),
        format!("the table takes up to {entries} entries, more than the limit of {length}")
    );
    let limit = LengthLimit::entries(length + 2);
    assert_eq!(SamplingTable::exponential(TableOptions::DEFAULT, limit), Ok(table(1.0)));
    let hot = TableOptions { temperature: 1e300, ..TableOptions::DEFAULT };
    assert_eq!(
        SamplingTable::exponential(hot, LengthLimit::UNLIMITED).unwrap_err(),
        TableError::TooLong { entries: u64::MAX, limit: LengthLimit::UNLIMITED }
    );
}

#[test]
fn a_cut_table_stops_before_its_first_weight_below_the_least() {
    let table = SamplingTable::new(vec![8, 5, 3, 3, 1, 4]);
    assert_eq!(table.cut_below(3).entries(), [8, 5, 3, 3]);
    assert_eq!(table.cut_below(9).entries(), [] as [u64; 0]);
    assert_eq!(table.cut_below(0), table);
}

#[test]
fn the_count_of_nodes_bounds_the_nodes_the_term_of_a_table_adds() {
    for table in [table(1.0), table(0.25), SamplingTable::new(Vec::new())] {
        let mut store = lambda_term::TermStore::new();
        let nodes = table.term_nodes();
        table.term(&mut store, NodeLimit::nodes(nodes as u64)).unwrap();
        assert!(store.len() <= nodes, "{} against {nodes}", store.len());
        let limit = NodeLimit::nodes(nodes as u64 - 1);
        let refused = table.term(&mut store, limit).err().unwrap();
        assert_eq!(refused, TableTooLarge { nodes, limit });
        assert_eq!(
            refused.to_string(),
            format!(
                "the term of the table takes up to {nodes} nodes, more than the limit of {}",
                nodes - 1
            )
        );
    }
}

#[test]
fn a_draw_by_weights_is_as_likely_as_its_weight() {
    let weights: Vec<Natural> = [1_u64, 0, 3, 4].into_iter().map(Natural::from).collect();
    let mut counts = [0_u32; 4];
    let mut state = Natural::one();
    for _ in 0..8_000 {
        let drawn = draw_weighted(&weights, state);
        counts[usize::try_from(&drawn.index).unwrap()] += 1;
        state = drawn.state;
    }
    // One in eight, never, three in eight and a half, each within a few
    // standard deviations.
    assert_eq!(counts[1], 0);
    for (count, expected) in [(counts[0], 1_000), (counts[2], 3_000), (counts[3], 4_000)] {
        assert!(count.abs_diff(expected) < 160, "{counts:?}");
    }
}

#[test]
fn a_draw_with_nothing_to_draw_leaves_the_state_as_it_was() {
    let state = Natural::from(77_u64);
    let nothing = Drawn { index: Natural::zero(), state: state.clone() };
    assert_eq!(draw_weighted(&[], state.clone()), nothing);
    assert_eq!(draw_weighted(&[Natural::zero(), Natural::zero()], state.clone()), nothing);
    assert_eq!(SamplingTable::new(vec![0, 5]).draw(&[Integer::from(3)], state.clone()), nothing);
    assert_eq!(table(1.0).draw(&[], state), nothing);
}

#[test]
fn the_term_draws_the_token_the_table_draws_natively() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let samples = components.control.sample;
    for (temperature, count, seed) in [(1.0, 40, 3), (0.7, 33, 5), (2.0, 24, 9), (1.0, 64, 11)] {
        let table = table(temperature);
        let logits = logits(count, seed);
        for state in [1, 399_268_537] {
            let expected = table.draw(&logits, Natural::from(state));
            let drawn = drawn_as_term(&mut library, &samples, &table, &logits, state);
            assert_eq!(drawn, expected, "{temperature} {count} {seed} {state}");
        }
    }
}

#[test]
fn a_table_cut_below_draws_only_what_it_keeps() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let samples = components.control.sample;
    // Within a tenth of the likeliest's weight: the three greatest.
    let table = table(1.0).cut_below(1 << 15 >> 3);
    let logits: Vec<Integer> = [0, 600, 100, 590, 2, 595].into_iter().map(Integer::from).collect();
    let mut state = 1;
    for _ in 0..6 {
        let drawn = drawn_as_term(&mut library, &samples, &table, &logits, state);
        assert_eq!(drawn, table.draw(&logits, Natural::from(state)));
        assert!([1, 3, 5].contains(&u64::try_from(&drawn.index).unwrap()), "{drawn:?}");
        state = u64::try_from(&drawn.state).unwrap();
    }
}

#[test]
fn a_specified_table_reads_as_its_entries() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let (tries, pairs) = (components.data.trie, components.data.pair);
    let table = SamplingTable::new(vec![9, 4, 0, 2]);
    let store = library.store_mut();
    let term = table.term(store, DEFAULT_NODE_LIMIT).unwrap();
    let length = pairs.first().apply(&term, store);
    assert_eq!(library.evaluate(length.term(), FUEL), Ok(Natural::from(4_u64)));
    let store = library.store_mut();
    let trie = pairs.second().apply(&term, store);
    for (distance, expected) in [(0_u64, 9_u64), (1, 4), (2, 0), (3, 2), (4, 0), (1 << 40, 0)] {
        let store = library.store_mut();
        let read: Specified<_> =
            tries.get().apply_to(Natural::from(distance), store).apply(&trie, store);
        assert_eq!(read.reference(), Ok(&Natural::from(expected)));
        assert_eq!(library.evaluate(read.term(), FUEL), Ok(Natural::from(expected)));
    }
}

#[test]
fn the_law_of_logits_within_reach_draws_the_first_at_every_size() {
    let table = laws::table_at_one();
    for size in laws::SIZES {
        let row = laws::within_reach(usize::try_from(128 * size).unwrap());
        let greatest = row[0].clone();
        let weighed = |logit: &Integer| table.get(&(greatest.clone() - logit.clone()).magnitude());
        assert!(row.iter().all(|logit| weighed(logit) > 0), "at the size {size}");
        let drawn = table.draw(&row, Natural::from(laws::START));
        assert_eq!(drawn.index, 0, "at the size {size}");
    }
}
