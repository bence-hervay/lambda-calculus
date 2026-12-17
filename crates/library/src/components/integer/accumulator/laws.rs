//! How the costs of the accumulator grow: with the bits of what is added,
//! and not with the length of the accumulator it is added into.
//!
//! The laws that matter are those of an eight-bit number added into
//! accumulators of every length: each is a constant. `integer_add`, in
//! sign and magnitude, walks the longer of its two numbers when their signs
//! differ (its law `integer_add x -x` grows with both), which is what
//! adding a small activation into a long sum of a row of either sign
//! comes to. Should an addition here come to walk the accumulator again,
//! these laws fail.

use lambda_reduce::MachineOptions;
use lambda_term::TermId;
use lambda_term::random::Xorshift;

use super::Accumulators;
use crate::Library;
use crate::cost::law::{Growth, Input, Pattern, Seed, Shape, Unit, Workload};
use crate::number::{Integer, Natural};
use crate::reference::Specified;
use crate::typed::{Accumulator, Function2, List, Prepared, Signed, Typed};

/// Every input pattern, for operations that cost the same on all numbers of
/// a length.
const EVERY_PATTERN: [Pattern; 4] =
    [Pattern::Ones, Pattern::Power, Pattern::Alternating, Pattern::Random(Seed(1))];

/// The eight-bit number that is added into accumulators of every length:
/// 1011 0101, digits of every kind.
const EIGHT_BITS: i64 = 181;

/// An accumulator far longer than anything added in the laws of the bits
/// of what is added: 4⁴⁰, zeros below a one, so that no carry runs into
/// it.
fn long_accumulator() -> Integer {
    Integer::from(Natural::from(1_u64) << 80)
}

/// A law of the beta-steps on the default machine.
fn law(
    name: &'static str,
    workload: Workload,
    patterns: &[Pattern],
    sizes: std::ops::RangeInclusive<u64>,
    shape: Shape,
) -> Growth {
    Growth {
        name: name.into(),
        workload,
        patterns: patterns.to_vec(),
        sizes,
        unit: Unit::BetaSteps,
        machine: MachineOptions::DEFAULT,
        shape,
    }
}

/// A polynomial law of degree `degree` with the band `low..=high`.
const fn polynomial(degree: u32, low: u64, high: u64) -> Shape {
    Shape::Polynomial { degree, leading: low..=high }
}

/// `operation (accumulator_prepare x) acc`, with `x` and `acc` made of the
/// input.
fn prepared_into(
    accumulators: &Accumulators,
    operation: Specified<Function2<Prepared, Accumulator, Accumulator>>,
    x: impl Fn(Input) -> Integer + 'static,
    accumulator: impl Fn(Input) -> Integer + 'static,
) -> Workload {
    let prepare = accumulators.prepare();
    Workload::new(move |library, input| {
        let store = library.store_mut();
        let prepared = prepare.apply_to(x(input), store);
        let into = Specified::<Accumulator>::value(accumulator(input), store);
        operation.apply(&prepared, store).apply(&into, store).term().term()
    })
}

/// `operation acc x`, with `acc` and `x` made of the input.
fn by_name(
    operation: Specified<Function2<Accumulator, Signed, Accumulator>>,
    accumulator: impl Fn(Input) -> Integer + 'static,
    x: impl Fn(Input) -> Integer + 'static,
) -> Workload {
    Workload::new(move |library, input| {
        let store = library.store_mut();
        let into = Specified::<Accumulator>::value(accumulator(input), store);
        operation.apply(&into, store).apply_to(x(input), store).term().term()
    })
}

/// `accumulator_multiplier x y acc`, with `x`, `y` and `acc` made of the
/// input.
fn multiplied(
    accumulators: &Accumulators,
    x: impl Fn(Input) -> Integer + 'static,
    y: impl Fn(Input) -> Integer + 'static,
    accumulator: impl Fn(Input) -> Integer + 'static,
) -> Workload {
    let multiplier = accumulators.multiplier();
    Workload::new(move |library, input| {
        let store = library.store_mut();
        let into = Specified::<Accumulator>::value(accumulator(input), store);
        multiplier
            .apply_to(x(input), store)
            .apply_to(y(input), store)
            .apply(&into, store)
            .term()
            .term()
    })
}

/// `map (accumulator_dot u) [v, …, v]`, `k` copies of `v`: eight entries
/// each, all 181 in `u` and 181 and −181 by turns in `v`, so that every dot
/// product is zero and reads back the same.
fn dots(accumulators: &Accumulators) -> Workload {
    let dot = accumulators.dot();
    Workload::new(move |library, input| {
        let map = library.lookup("map").expect("the standard library has map");
        let u: Vec<Integer> = vec![Integer::from(EIGHT_BITS); 8];
        let v: Vec<Integer> = (0..8)
            .map(|i| Integer::from(if i % 2 == 0 { EIGHT_BITS } else { -EIGHT_BITS }))
            .collect();
        let copies = usize::try_from(input.size).expect("a law's size fits a usize");
        let store = library.store_mut();
        let kept = dot.apply_to(u, store).term().term();
        let vectors = Specified::<List<List<Signed>>>::value(vec![v; copies], store).term().term();
        let mapped = store.app(map, kept);
        store.app(mapped, vectors)
    })
}

/// The input on twice its bits, as a positive integer.
fn in_pairs(input: Input) -> Integer {
    Integer::from(input.in_pairs().natural())
}

/// A ternary matrix of sixteen rows and `k` columns, about 42% of it zero
/// as in a model of ternary weights, and `k` activations from −127 to 127,
/// drawn from the seed of the input.
fn ternary_rows(input: Input) -> (Vec<Vec<Integer>>, Vec<Integer>) {
    let Pattern::Random(Seed(seed)) = input.pattern else {
        unreachable!("the law of rows is measured on random inputs only")
    };
    let mut draws =
        Xorshift::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ input.size.wrapping_add(1));
    let mut next = move || draws.next_u64();
    let columns = usize::try_from(input.size).expect("a law's size fits a usize");
    let matrix = (0..16)
        .map(|_| {
            (0..columns)
                .map(|_| {
                    let draw = next() % 100;
                    Integer::from(if draw < 42 {
                        0
                    } else if draw % 2 == 0 {
                        1
                    } else {
                        -1
                    })
                })
                .collect()
        })
        .collect();
    let vector = (0..columns).map(|_| Integer::from((next() % 255) as i64 - 127)).collect();
    (matrix, vector)
}

/// The laws of the group, a component at a time, in the order the closed
/// forms list them.
pub(super) fn laws(accumulators: &Accumulators) -> Vec<Growth> {
    [
        add_prepared_laws(accumulators),
        subtract_prepared_laws(accumulators),
        add_and_subtract_laws(accumulators),
        value_laws(accumulators),
        multiplier_laws(accumulators),
        dot_laws(accumulators),
        drop_digits_laws(accumulators),
        top_laws(accumulators),
        rows_laws(accumulators),
        ternary_rows_laws(accumulators),
        tabled_rows_laws(accumulators),
        digit_rows_laws(accumulators),
        multiplier_rows_laws(accumulators),
        lookup_rows_laws(accumulators),
        lookup_wide_rows_laws(accumulators),
        digit_rows_vector_laws(accumulators),
        attention_laws(accumulators),
    ]
    .into_iter()
    .flatten()
    .collect()
}

/// The laws of `accumulator_add_prepared`.
fn add_prepared_laws(accumulators: &Accumulators) -> Vec<Growth> {
    vec![
        // What a prepared activation costs, preparing it included: the
        // bits of the activation, two a step, whatever the accumulator.
        law(
            "accumulator_add_prepared x acc (x of 2k bits, acc of 81)",
            prepared_into(accumulators, accumulators.add_prepared(), in_pairs, |_| {
                long_accumulator()
            }),
            &EVERY_PATTERN,
            1..=12,
            polynomial(1, 30, 48),
        ),
        // The claim of the group: an eight-bit number costs the same added
        // into an accumulator of any length. On zeros (power) and on digits
        // that take a carry without passing it on (alternating) no carry
        // runs past the number; a run of threes would carry through all of
        // them, as it must.
        law(
            "accumulator_add_prepared 181 acc (acc of 2k bits)",
            prepared_into(
                accumulators,
                accumulators.add_prepared(),
                |_| Integer::from(EIGHT_BITS),
                in_pairs,
            ),
            &[Pattern::Power, Pattern::Alternating],
            6..=20,
            polynomial(0, 152, 251),
        ),
    ]
}

/// The law of `accumulator_subtract_prepared`.
fn subtract_prepared_laws(accumulators: &Accumulators) -> Vec<Growth> {
    vec![
        // Taking away borrows through zeros as adding carries through
        // threes, so the law is on threes (ones) instead of zeros.
        law(
            "accumulator_subtract_prepared 181 acc (acc of 2k bits)",
            prepared_into(
                accumulators,
                accumulators.subtract_prepared(),
                |_| Integer::from(EIGHT_BITS),
                in_pairs,
            ),
            &[Pattern::Ones, Pattern::Alternating],
            6..=20,
            polynomial(0, 152, 251),
        ),
    ]
}

/// The laws of `accumulator_add` and `accumulator_subtract`, together
/// because the list takes them by turns.
fn add_and_subtract_laws(accumulators: &Accumulators) -> Vec<Growth> {
    vec![
        law(
            "accumulator_add acc 181 (acc of 2k bits)",
            by_name(accumulators.add(), in_pairs, |_| Integer::from(EIGHT_BITS)),
            &[Pattern::Power, Pattern::Alternating],
            6..=20,
            polynomial(0, 92, 138),
        ),
        law(
            "accumulator_subtract acc 181 (acc of 2k bits)",
            by_name(accumulators.subtract(), in_pairs, |_| Integer::from(EIGHT_BITS)),
            &[Pattern::Ones, Pattern::Alternating],
            6..=20,
            polynomial(0, 92, 138),
        ),
        law(
            "accumulator_add acc x (x of 2k bits, acc of 81)",
            by_name(accumulators.add(), |_| long_accumulator(), in_pairs),
            &EVERY_PATTERN,
            1..=12,
            polynomial(1, 14, 22),
        ),
    ]
}

/// The law of `accumulator_value`.
fn value_laws(accumulators: &Accumulators) -> Vec<Growth> {
    let value = accumulators.value();
    vec![law(
        "accumulator_value x (2k bits)",
        Workload::new(move |library, input| {
            value.apply_to(in_pairs(input), library.store_mut()).term().term()
        }),
        &EVERY_PATTERN,
        1..=12,
        polynomial(1, 12, 20),
    )]
}

/// The laws of `accumulator_multiplier`.
fn multiplier_laws(accumulators: &Accumulators) -> Vec<Growth> {
    vec![
        // A product reads y two bits a digit and adds a multiple of x for
        // every digit that is not zero: on threes (ones), the multiple 3x
        // at every digit.
        law(
            "accumulator_multiplier 181 y acc (y of 2k bits, acc of 81)",
            multiplied(
                accumulators,
                |_| Integer::from(EIGHT_BITS),
                in_pairs,
                |_| long_accumulator(),
            ),
            &[Pattern::Ones, Pattern::Alternating],
            1..=12,
            polynomial(1, 42, 70),
        ),
        // Preparing x and adding its multiples: the bits of x. From two
        // digits, where the carry out of the top of 3x on ones has settled.
        law(
            "accumulator_multiplier x 181 acc (x of 2k bits, acc of 81)",
            multiplied(
                accumulators,
                in_pairs,
                |_| Integer::from(EIGHT_BITS),
                |_| long_accumulator(),
            ),
            &[Pattern::Ones, Pattern::Power, Pattern::Alternating],
            2..=12,
            polynomial(1, 92, 154),
        ),
        // And nothing in the length of the accumulator, once it is longer
        // than the product.
        law(
            "accumulator_multiplier 181 181 acc (acc of 2k bits)",
            multiplied(
                accumulators,
                |_| Integer::from(EIGHT_BITS),
                |_| Integer::from(EIGHT_BITS),
                in_pairs,
            ),
            &[Pattern::Power, Pattern::Alternating],
            10..=24,
            polynomial(0, 590, 1010),
        ),
    ]
}

/// The law of `accumulator_dot` kept and applied to many vectors.
fn dot_laws(accumulators: &Accumulators) -> Vec<Growth> {
    vec![
        // A vector kept as accumulator_dot u is made multipliers once: every
        // further vector costs its products alone.
        law(
            "map (accumulator_dot u) (k vectors of 8 entries of 8 bits)",
            dots(accumulators),
            &[Pattern::Ones],
            1..=8,
            polynomial(1, 1380, 2290),
        ),
    ]
}

/// The law of `accumulator_drop_digits`.
fn drop_digits_laws(accumulators: &Accumulators) -> Vec<Growth> {
    let drop_digits = accumulators.drop_digits();
    vec![
        // Every digit dropped: each is looked at once, and the end left is
        // read back.
        law(
            "accumulator_drop_digits k x (x of 2k bits)",
            Workload::new(move |library, input| {
                let store = library.store_mut();
                let into = Specified::<Accumulator>::value(in_pairs(input), store);
                drop_digits.apply_to(input.size, store).apply(&into, store).term().term()
            }),
            &[Pattern::Ones, Pattern::Power, Pattern::Alternating],
            1..=16,
            polynomial(1, 7, 11),
        ),
    ]
}

/// The laws of `accumulator_top`.
fn top_laws(accumulators: &Accumulators) -> Vec<Growth> {
    let top = accumulators.top();
    let top_all = top.clone();
    vec![
        // The top two bits of a number of 2k: every digit is walked up, and
        // the count of the digits below the top one is read, which carries
        // through more of its bits at some sizes than at others.
        law(
            "accumulator_top 2 x (x of 2k bits)",
            Workload::new(move |library, input| {
                let store = library.store_mut();
                let into = Specified::<Accumulator>::value(in_pairs(input), store);
                top.apply_to(2, store).apply(&into, store).term().term()
            }),
            &[Pattern::Ones, Pattern::Power, Pattern::Alternating],
            16..=48,
            // 24 to 27 a digit with sharing; the top is wide enough for the
            // machine without it, 29 to 32.
            Shape::Bounded { degree: 1, leading: 18..=33 },
        ),
        // All 2k bits of a number of 2k kept: every digit is walked up and
        // taken on the way down.
        law(
            "accumulator_top 2k x (x of 2k bits)",
            Workload::new(move |library, input| {
                let store = library.store_mut();
                let into = Specified::<Accumulator>::value(in_pairs(input), store);
                top_all.apply_to(2 * input.size, store).apply(&into, store).term().term()
            }),
            &[Pattern::Ones, Pattern::Power, Pattern::Alternating],
            1..=16,
            polynomial(1, 32, 52),
        ),
    ]
}

/// The law of `accumulator_rows`.
fn rows_laws(accumulators: &Accumulators) -> Vec<Growth> {
    let rows = accumulators.rows();
    vec![
        // A matrix of ternary weights, sixteen rows of k: each column is an
        // activation prepared once and added or taken away by the rows
        // whose weight is not zero. Per column, the sixteen weights and the
        // preparation, which a matrix of more rows shares further; the
        // reading back of the rows counts against the band at the small
        // sizes, and random weights make the count no polynomial. The band
        // covers the machine that shares no closed subterm, which repeats
        // a little of the preparation.
        law(
            "accumulator_rows m v (16 × k ternary, 8-bit activations)",
            Workload::new(move |library, input| {
                let (matrix, vector) = ternary_rows(input);
                let store = library.store_mut();
                rows.apply_to(matrix, store).apply_to(vector, store).term().term()
            }),
            &[Pattern::Random(Seed(1)), Pattern::Random(Seed(2))],
            16..=48,
            Shape::Bounded { degree: 1, leading: 690..=1150 },
        ),
    ]
}

/// The laws of `accumulator_ternary_four_rows` and
/// `accumulator_ternary_five_rows`, together because the list takes them by
/// turns.
fn ternary_rows_laws(accumulators: &Accumulators) -> Vec<Growth> {
    let ternary_four = accumulators.ternary_rows::<4>();
    let ternary_four_columns = ternary_four.clone();
    let ternary_five = accumulators.ternary_rows::<5>();
    let ternary_five_columns = ternary_five.clone();
    vec![
        // The same matrices by ternary blocks of four and of five: every
        // block of activations builds the entries of its table that the
        // sixteen rows ask for, and every block of weights adds one. Per
        // column, a share of the table and of the sixteen additions of its
        // block; random weights make the count no polynomial.
        law(
            "accumulator_ternary_four_rows m v (16 × k ternary, 8-bit activations)",
            Workload::new(move |library, input| {
                let (matrix, vector) = ternary_rows(input);
                let store = library.store_mut();
                ternary_four_columns.apply_to(matrix, store).apply_to(vector, store).term().term()
            }),
            &[Pattern::Random(Seed(1)), Pattern::Random(Seed(2))],
            16..=48,
            // 1 117 to 1 385 a column with sharing, and up to 1 574 on the
            // machine without it.
            Shape::Bounded { degree: 1, leading: 840..=1_650 },
        ),
        law(
            "accumulator_ternary_five_rows m v (16 × k ternary, 8-bit activations)",
            Workload::new(move |library, input| {
                let (matrix, vector) = ternary_rows(input);
                let store = library.store_mut();
                ternary_five_columns.apply_to(matrix, store).apply_to(vector, store).term().term()
            }),
            &[Pattern::Random(Seed(1)), Pattern::Random(Seed(2))],
            16..=48,
            // 1 117 to 1 385 a column with sharing, and up to 1 574 on the
            // machine without it.
            Shape::Bounded { degree: 1, leading: 840..=1_650 },
        ),
        // Ternary rows that repeat every 64 rows: the tables are built in
        // the first block, and every further block adds an entry for each
        // block of weights and compiles nothing.
        law(
            "accumulator_ternary_four_rows m v (64k rows of 60 ternary)",
            Workload::new(move |library, input| {
                let (matrix, vector) = ternary_blocks_case(64 * input.size);
                let store = library.store_mut();
                ternary_four.apply_to(matrix, store).apply_to(vector, store).term().term()
            }),
            &[Pattern::Ones],
            1..=6,
            polynomial(1, 46_900, 78_200),
        ),
        law(
            "accumulator_ternary_five_rows m v (64k rows of 60 ternary)",
            Workload::new(move |library, input| {
                let (matrix, vector) = ternary_blocks_case(64 * input.size);
                let store = library.store_mut();
                ternary_five.apply_to(matrix, store).apply_to(vector, store).term().term()
            }),
            &[Pattern::Ones],
            1..=6,
            polynomial(1, 41_100, 68_400),
        ),
    ]
}

/// The laws of `accumulator_tabled_rows`.
fn tabled_rows_laws(accumulators: &Accumulators) -> Vec<Growth> {
    let tabled_rows = accumulators.tabled_rows();
    let tabled_rows_once = tabled_rows.clone();
    vec![
        // Tabled rows whose columns hold the same 64 magnitudes in every 64
        // rows: the tables are built once, and every further block of rows
        // costs what the first did past them, one addition a weight.
        law(
            "accumulator_tabled_rows m v (64k rows of 4, 64 magnitudes a column)",
            Workload::new(move |library, input| {
                let (matrix, vector) = tabled(64 * input.size, 64);
                let store = library.store_mut();
                tabled_rows.apply_to(matrix, store).apply_to(vector, store).term().term()
            }),
            &[Pattern::Ones],
            1..=8,
            polynomial(1, 41_200, 68_600),
        ),
        // Tabled rows of as many magnitudes a column as rows: every weight
        // builds its entry as well as adding it.
        law(
            "accumulator_tabled_rows m v (16k rows of 4, as many magnitudes)",
            Workload::new(move |library, input| {
                let (matrix, vector) = tabled(16 * input.size, 16 * input.size);
                let store = library.store_mut();
                tabled_rows_once.apply_to(matrix, store).apply_to(vector, store).term().term()
            }),
            &[Pattern::Ones],
            2..=15,
            // 32 400 to 35 200 for every sixteen rows with sharing, and up to
            // 37 500 on the machine without it.
            Shape::Bounded { degree: 1, leading: 24_300..=40_500 },
        ),
    ]
}

/// The law of `accumulator_digit_rows` in the rows, on the matrices the
/// three forms after it are measured on too.
fn digit_rows_laws(accumulators: &Accumulators) -> Vec<Growth> {
    let digit_rows = accumulators.digit_rows();
    vec![
        // Rows by tables of digits whose columns repeat every 64 rows: the
        // tables are built in the first block, and every further block costs
        // what the first did past them, the compiling of its rows included.
        law(
            "accumulator_digit_rows m v (64k rows of 4, twelve-bit weights)",
            Workload::new(move |library, input| {
                let (matrix, vector) = digit_rows_case(64 * input.size, 11);
                let store = library.store_mut();
                digit_rows.apply_to(matrix, store).apply_to(vector, store).term().term()
            }),
            &[Pattern::Ones],
            1..=8,
            polynomial(1, 71_100, 118_400),
        ),
    ]
}

/// The law of `accumulator_multiplier_rows`.
fn multiplier_rows_laws(accumulators: &Accumulators) -> Vec<Growth> {
    let multiplier_rows = accumulators.multiplier_rows();
    vec![
        // The same matrices by multipliers: nothing is compiled, and every
        // weight is read by its digits against the multiples of its
        // activation, which are made once for all the rows.
        law(
            "accumulator_multiplier_rows m v (64k rows of 4, twelve-bit weights)",
            Workload::new(move |library, input| {
                let (matrix, vector) = digit_rows_case(64 * input.size, 11);
                let store = library.store_mut();
                multiplier_rows.apply_to(matrix, store).apply_to(vector, store).term().term()
            }),
            &[Pattern::Ones],
            1..=8,
            polynomial(1, 66_500, 110_800),
        ),
    ]
}

/// The law of `accumulator_lookup_rows`.
fn lookup_rows_laws(accumulators: &Accumulators) -> Vec<Growth> {
    let lookup_rows = accumulators.lookup_rows();
    vec![
        // The same matrices by lookups: the rows are written as paths into
        // the tables, which are built in the first block, and every further
        // block adds two entries a weight and compiles nothing.
        law(
            "accumulator_lookup_rows m v (64k rows of 4, twelve-bit weights)",
            Workload::new(move |library, input| {
                let (matrix, vector) = digit_rows_case(64 * input.size, 11);
                let store = library.store_mut();
                lookup_rows.apply_to(matrix, store).apply_to(vector, store).term().term()
            }),
            &[Pattern::Ones],
            1..=8,
            polynomial(1, 54_900, 91_500),
        ),
    ]
}

/// The law of `accumulator_lookup_wide_rows`.
fn lookup_wide_rows_laws(accumulators: &Accumulators) -> Vec<Growth> {
    let lookup_wide_rows = accumulators.lookup_wide_rows();
    vec![
        // Matrices of fourteen-bit weights by wide lookups, three digits a
        // weight on the same tables: every further block of rows adds an
        // entry a digit that is not zero.
        law(
            "accumulator_lookup_wide_rows m v (64k rows of 4, fourteen-bit weights)",
            Workload::new(move |library, input| {
                let (matrix, vector) = digit_rows_case(64 * input.size, 13);
                let store = library.store_mut();
                lookup_wide_rows.apply_to(matrix, store).apply_to(vector, store).term().term()
            }),
            &[Pattern::Ones],
            1..=8,
            polynomial(1, 88_700, 147_800),
        ),
    ]
}

/// The laws of `accumulator_digit_rows` in its vectors: how many a
/// compiled matrix is applied to, and how long their activations are.
fn digit_rows_vector_laws(accumulators: &Accumulators) -> Vec<Growth> {
    let digit_rows_kept = accumulators.digit_rows();
    let digit_rows_digits = digit_rows_kept.clone();
    vec![
        // The rows compiled once and applied to k vectors, as a session
        // keeps them: every vector builds its tables and adds its entries.
        law(
            "map (accumulator_digit_rows m) (k vectors, m of 64 rows of 4)",
            Workload::new(move |library, input| {
                let (matrix, vector) = digit_rows_case(64, 11);
                let copies = usize::try_from(input.size).expect("a law's size fits a usize");
                let map = library.lookup("map").expect("the standard library has map");
                let store = library.store_mut();
                let kept = digit_rows_kept.apply_to(matrix, store).term().term();
                let vectors = Specified::<List<List<Signed>>>::value(vec![vector; copies], store)
                    .term()
                    .term();
                let mapped = store.app(map, kept);
                store.app(mapped, vectors)
            }),
            &[Pattern::Ones],
            1..=12,
            polynomial(1, 77_300, 128_700),
        ),
        // The digits of the activations: an entry is a multiple of its
        // activation, and adding it walks its digits. From sixteen bits on,
        // where every entry is longer than the digits of its multiple.
        law(
            "accumulator_digit_rows m v (16 rows of 4, activations of 2k bits)",
            Workload::new(move |library, input| {
                let (matrix, _) = digit_rows_case(16, 11);
                let activation = in_pairs(input);
                let vector =
                    vec![activation.clone(), -activation.clone(), activation.clone(), -activation];
                let store = library.store_mut();
                digit_rows_digits.apply_to(matrix, store).apply_to(vector, store).term().term()
            }),
            &[Pattern::Ones, Pattern::Alternating],
            8..=32,
            polynomial(1, 2_660, 4_430),
        ),
    ]
}

/// The laws of `accumulator_dot` on the shapes of attention.
fn attention_laws(accumulators: &Accumulators) -> Vec<Growth> {
    let dot = accumulators.dot();
    let dot_weighted = dot.clone();
    vec![
        // Attention's scores: k keys of 64 entries against a query, both
        // drawn as stories260K's are. Every key is a dot product with the
        // query, prepared once, which the band absorbs at the small sizes.
        law(
            "map (accumulator_dot v) m (k rows of 64, as attention's scores)",
            Workload::new(move |library, input| {
                let (matrix, vector) = attention(input, (input.size, 64), &KEYS, &QUERIES, true);
                rows_by_dot(library, &dot, matrix, vector)
            }),
            &[Pattern::Random(Seed(1)), Pattern::Random(Seed(2))],
            8..=32,
            // 17 000 to 18 000 a key from 24 keys on, up to 21 000 at eight,
            // where the preparing of the query weighs; 21 800 at most on the
            // machine without sharing.
            Shape::Bounded { degree: 1, leading: 13_100..=22_500 },
        ),
        // Attention's weighted values: 64 rows of 16k values against the
        // weights of 16k positions, drawn as stories260K's are, two in five
        // of the weights zero; fewer positions would leave the count to the
        // few weights drawn.
        law(
            "map (accumulator_dot v) m (64 rows of 16k, as attention's weighted values)",
            Workload::new(move |library, input| {
                let positions = 16 * input.size;
                let (matrix, vector) = attention(input, (64, positions), &VALUES, &POWERS, false);
                rows_by_dot(library, &dot_weighted, matrix, vector)
            }),
            &[Pattern::Random(Seed(1)), Pattern::Random(Seed(2))],
            8..=12,
            // 90 000 to 117 000 for every sixteen positions, as many weights
            // are drawn zero or not, and 118 500 at most without sharing.
            Shape::Bounded { degree: 1, leading: 77_000..=129_000 },
        ),
    ]
}

/// `map (accumulator_dot vector) matrix`: every row of computed numbers a
/// dot product with the vector, prepared once.
fn rows_by_dot(
    library: &mut Library,
    dot: &Specified<Function2<List<Signed>, List<Signed>, Signed>>,
    matrix: Vec<Vec<Integer>>,
    vector: Vec<Integer>,
) -> TermId {
    let map = library.lookup("map").expect("the standard library defines map");
    let store = library.store_mut();
    let prepared = dot.apply_to(vector, store).term().term();
    let matrix = Typed::<List<List<Signed>>>::encode(&matrix, store).term();
    store.app_many(map, [prepared, matrix])
}

/// How many in a thousand of the entries of a head's keys have each number
/// of bits, from none, in stories260K's integer pass (its default
/// fractions, the last eight of 64 positions, greedy from the first token).
const KEYS: [u32; 14] = [0, 1, 4, 5, 12, 22, 46, 80, 116, 186, 245, 183, 77, 23];
/// The same of its queries.
const QUERIES: [u32; 13] = [2, 4, 8, 15, 30, 59, 103, 153, 192, 202, 149, 69, 14];
/// The same of its values.
const VALUES: [u32; 11] = [4, 8, 12, 30, 62, 109, 188, 296, 238, 52, 1];
/// The same of the weights of the positions, the powers of the scores,
/// which are never negative.
const POWERS: [u32; 12] = [404, 61, 52, 57, 60, 62, 65, 65, 61, 49, 32, 32];

/// A matrix of `rows × columns` and a vector of `columns`, whose entries
/// have as many bits as the histograms say in a thousand, a magnitude
/// drawn evenly among those of that length; the matrix's entries take
/// either sign, and the vector's too if `signed`.
fn attention(
    input: Input,
    (rows, columns): (u64, u64),
    matrix_bits: &[u32],
    vector_bits: &[u32],
    signed: bool,
) -> (Vec<Vec<Integer>>, Vec<Integer>) {
    let Pattern::Random(Seed(seed)) = input.pattern else {
        unreachable!("the laws of attention are measured on random inputs only")
    };
    let mut draws =
        Xorshift::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ input.size.wrapping_add(1));
    let mut next = move || draws.next_u64();
    let mut draw = |histogram: &[u32], signed: bool| {
        let mut chosen = next() % 1000;
        let bits = histogram
            .iter()
            .position(|&share| {
                let here = chosen < u64::from(share);
                chosen = chosen.saturating_sub(u64::from(share));
                here
            })
            .unwrap_or(histogram.len() - 1);
        let magnitude = match bits {
            0 => 0,
            bits => (1_i64 << (bits - 1)) + (next() % (1 << (bits - 1))) as i64,
        };
        Integer::from(if signed && next() % 2 == 0 { -magnitude } else { magnitude })
    };
    let matrix =
        (0..rows).map(|_| (0..columns).map(|_| draw(matrix_bits, true)).collect()).collect();
    let vector = (0..columns).map(|_| draw(vector_bits, signed)).collect();
    (matrix, vector)
}

/// A matrix of `rows` rows of four columns, whose columns hold `distinct`
/// magnitudes from 1 to 255, a third of them negative, row `i` the
/// `i mod distinct`-th, so that every `distinct` rows repeat the first; and
/// four activations of eleven bits, two of them negative.
fn tabled(rows: u64, distinct: u64) -> (Vec<Vec<Integer>>, Vec<Integer>) {
    let magnitude = |index: u64| 1 + index * 254 / distinct.saturating_sub(1).max(1);
    let matrix = (0..rows)
        .map(|row| {
            let index = row % distinct;
            (0..4_u64)
                .map(|column| {
                    let value = i64::try_from(magnitude((index + column * 5) % distinct))
                        .expect("a magnitude below 256");
                    Integer::from(if (index + column).is_multiple_of(3) { -value } else { value })
                })
                .collect()
        })
        .collect();
    let vector = [1_234_i64, -2_047, 777, -1_500].map(Integer::from).to_vec();
    (matrix, vector)
}

/// A matrix of `rows` rows of 60 ternary weights, which repeat every 64
/// rows, a third of them zero, drawn by a hash of their place, so that a
/// block of four takes some 45 patterns in 64 rows and one of five some
/// 55; and 60 activations of eight bits, a third negative.
fn ternary_blocks_case(rows: u64) -> (Vec<Vec<Integer>>, Vec<Integer>) {
    let trit = |place: u64| {
        let mut mixed = place.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed ^= mixed >> 31;
        mixed = mixed.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        mixed ^= mixed >> 29;
        Integer::from(i64::try_from(mixed % 3).expect("a trit") - 1)
    };
    let matrix = (0..rows)
        .map(|row| (0..60_u64).map(|column| trit(row % 64 * 60 + column)).collect())
        .collect();
    let vector = (0..60_i64)
        .map(|column| {
            let magnitude = column * 37 % 128;
            Integer::from(if column % 3 == 0 { -magnitude } else { magnitude })
        })
        .collect();
    (matrix, vector)
}

/// A matrix of `rows` rows of four columns, whose columns repeat every 64
/// rows, of magnitudes up to `bits` bits spread over all of them, a third
/// negative, so that their digits take every sign and the largest and
/// smallest values; and four activations of eleven bits, two negative.
fn digit_rows_case(rows: u64, bits: u32) -> (Vec<Vec<Integer>>, Vec<Integer>) {
    let largest = (1_u64 << bits) - 1;
    let matrix = (0..rows)
        .map(|row| {
            let index = row % 64;
            (0..4_u64)
                .map(|column| {
                    let magnitude = (index * 64 + column * 517) * 997 % (largest + 1);
                    let value = i64::try_from(magnitude).expect("a magnitude of a few bits");
                    Integer::from(if (index + column) % 3 == 0 { -value } else { value })
                })
                .collect()
        })
        .collect();
    let vector = [1_234_i64, -2_047, 777, -1_500].map(Integer::from).to_vec();
    (matrix, vector)
}
