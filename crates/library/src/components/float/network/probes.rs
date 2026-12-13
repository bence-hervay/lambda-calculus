//! Measurements, each an ignored test to run alone in release: what
//! `BitNet` b1.58 2B4T's float side costs piece by piece at its real
//! lengths, in binary32 and binary64, and what a choice of a token costs
//! at the lengths of two vocabularies.

use crate::StandardLibrary;
use crate::library::Library;
use crate::number::float::network;
use crate::number::{Floating, Integer, Natural};

type Single = Floating<24, 8>;

/// Prints what quantising a vector of `BitNet` b1.58's widths costs, the
/// residual stream's 2,560 entries and the hidden layer's 6,912, in
/// binary32 to eight bits: the beta-steps of the whole quantisation, the
/// format and the width worked out once, over the entries.
#[test]
#[ignore = "prints what a quantisation of BitNet's widths costs; minutes in release"]
fn probe_bitnet_quantisation() {
    use lambda_reduce::Fuel;

    use crate::encoding::Encoding;
    use crate::typed::{Church, Float, List, Pair, Signed};
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let quantize = components.float.network.quantize::<24, 8, 3>().term().term();
    let largest = components.float.network.vector_largest_magnitude::<24, 8, 3>().term().term();
    for width in [2_560_usize, 6_912] {
        let mut state = 0x2545_F491_4F6C_DD1D_u64 ^ width as u64;
        let entries: Vec<Single> = (0..width)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let unit =
                    f64::from(u32::try_from(state >> 40).expect("24 bits")) / f64::from(1 << 24);
                Floating::from_f32((4.0 * unit - 2.0) as f32)
            })
            .collect();
        let store = library.store_mut();
        let vector = List::<Float<24, 8>>::encode(&entries, store).term();
        let format = crate::encoding::float::format(24, 8, store);
        let eight = Church::encode(&8, store).term();
        let floor = Float::<24, 8>::encode(&Floating::from_f32(1.0e-5), store).term();
        let whole = store.app_many(quantize, [format, eight, floor, vector]);
        let alone = store.app(largest, vector);
        let per_entry = |steps: u64| steps as f64 / width as f64;
        let normalized = library.normalize(alone, Fuel::UNLIMITED).unwrap();
        let steps = normalized.metrics.beta_steps;
        println!(
            "float_vector_largest_magnitude of {width}: {steps}, {:.1} an entry",
            per_entry(steps)
        );
        let normalized = library.normalize(whole, Fuel::UNLIMITED).unwrap();
        let steps = normalized.metrics.beta_steps;
        println!("float_quantize of {width}: {steps}, {:.1} an entry", per_entry(steps));
        let expected = network::quantize(8, Floating::from_f32(1.0e-5), &entries);
        let found = Pair::<Float<24, 8>, List<Signed>>::decode(library.store(), normalized.term);
        assert_eq!(found.unwrap(), expected);
    }
}

/// `count` numbers of the format between −2 and 2 from `seed`, by a fixed
/// generator (xorshift), as activations are.
fn drawn<const P: usize, const W: usize>(
    seed: u64,
    count: usize,
    low: f64,
    high: f64,
) -> Vec<Floating<P, W>> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
            Floating::<53, 11>::from_f64(low + (high - low) * unit).convert::<P, W>()
        })
        .collect()
}

/// `x` rounded to the format of `P` and `W`.
fn of<const P: usize, const W: usize>(x: f64) -> Floating<P, W> {
    Floating::<53, 11>::from_f64(x).convert::<P, W>()
}

/// The beta-steps of reducing `source`, applied to `arguments`, and its normal form.
fn steps_of(
    library: &mut Library,
    function: lambda_term::TermId,
    arguments: Vec<lambda_term::TermId>,
) -> (u64, lambda_term::TermId) {
    let applied = library.store_mut().app_many(function, arguments);
    let normalized = library.normalize(applied, lambda_reduce::Fuel::UNLIMITED).expect("reduces");
    (normalized.metrics.beta_steps, normalized.term)
}

/// What `BitNet` b1.58 2B4T's float side costs, piece by piece, at its real
/// lengths, in the format of `P` and `W`.
fn measure_bitnet<const P: usize, const W: usize>(library: &mut Library, name: &str, exp: &str) {
    use crate::encoding::Encoding;
    use crate::typed::{Float, List, Pair, Signed};
    type Of<const P: usize, const W: usize> = Floating<P, W>;
    let format = crate::encoding::float::format(P as u64, W as u64, library.store_mut());
    let list = |library: &mut Library, numbers: &[Of<P, W>]| {
        List::<Float<P, W>>::encode(&numbers.to_vec(), library.store_mut()).term()
    };
    let number =
        |library: &mut Library, x: Of<P, W>| Float::<P, W>::encode(&x, library.store_mut()).term();
    let decode = |library: &Library, term| {
        List::<Float<P, W>>::decode(library.store(), term).expect("a list")
    };
    let epsilon = of::<P, W>(1.0e-5);
    for n in [2_560, 6_912] {
        let x = drawn::<P, W>(n as u64, n, -2.0, 2.0);
        let gains = drawn::<P, W>(n as u64 + 1, n, 0.5, 1.5);
        let function = library.lookup("float_rms_norm").unwrap();
        let arguments =
            vec![format, number(library, epsilon), list(library, &gains), list(library, &x)];
        let (steps, term) = steps_of(library, function, arguments);
        assert_eq!(decode(library, term), network::rms_norm(epsilon, &gains, &x));
        println!("{name} float_rms_norm of {n}: {steps}, {:.1} an entry", steps as f64 / n as f64);

        let floor = of::<P, W>(1.0e-5);
        let function = library.lookup("float_quantize").unwrap();
        let eight = crate::typed::Church::encode(&8, library.store_mut()).term();
        let arguments = vec![format, eight, number(library, floor), list(library, &x)];
        let (steps, term) = steps_of(library, function, arguments);
        let found = Pair::<Float<P, W>, List<Signed>>::decode(library.store(), term).unwrap();
        assert_eq!(found, network::quantize(8, floor, &x));
        println!("{name} float_quantize of {n}: {steps}, {:.1} an entry", steps as f64 / n as f64);
    }
    let n = 2_560;
    let x = drawn::<P, W>(7, n, -2.0, 2.0);
    let a = drawn::<P, W>(8, n, -2.0, 2.0);
    let function = library.lookup("float_vector_add").unwrap();
    let arguments = vec![format, list(library, &x), list(library, &a)];
    let (steps, term) = steps_of(library, function, arguments);
    assert_eq!(decode(library, term), network::vector_add(&x, &a));
    println!("{name} float_vector_add of {n}: {steps}, {:.1} an entry", steps as f64 / n as f64);

    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let sums: Vec<Integer> = (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            Integer::from((state >> 44) as i64 - (1 << 19))
        })
        .collect();
    let (weight, scale) = (of::<P, W>(0.0213), of::<P, W>(42.7));
    let function = library.lookup("float_dequantize").unwrap();
    let encoded = List::<Signed>::encode(&sums, library.store_mut()).term();
    let arguments = vec![format, number(library, weight), number(library, scale), encoded];
    let (steps, term) = steps_of(library, function, arguments);
    assert_eq!(decode(library, term), network::dequantize(weight, scale, &sums));
    println!("{name} float_dequantize of {n}: {steps}, {:.1} an entry", steps as f64 / n as f64);

    // The rotary table of heads of 128 at position 100, base 500,000.
    let turns: Vec<(Of<P, W>, Of<P, W>)> = (0..64)
        .map(|pair| {
            let angle = 100.0 / 500_000_f64.powf(f64::from(2 * pair) / 128.0);
            (of::<P, W>(angle.cos()), of::<P, W>(angle.sin()))
        })
        .collect();
    let function = library.lookup("float_rotate").unwrap();
    let table = List::<Pair<Float<P, W>, Float<P, W>>>::encode(&turns, library.store_mut()).term();
    let arguments = vec![format, table, list(library, &x)];
    let (steps, term) = steps_of(library, function, arguments);
    assert_eq!(decode(library, term), network::rotate(&turns, &x));
    println!("{name} float_rotate of {n}: {steps}, {:.1} a pair", steps as f64 / (n / 2) as f64);

    let n = 6_912;
    let (gate, up) = (drawn::<P, W>(9, n, -2.0, 2.0), drawn::<P, W>(10, n, -2.0, 2.0));
    let function = library.lookup("float_squared_gated_unit").unwrap();
    let arguments = vec![format, list(library, &gate), list(library, &up)];
    let (steps, term) = steps_of(library, function, arguments);
    assert_eq!(decode(library, term), network::squared_gated_unit(&gate, &up));
    println!(
        "{name} float_squared_gated_unit of {n}: {steps}, {:.1} an entry",
        steps as f64 / n as f64
    );

    // A dot product of 128, as a score is.
    let (q, k) = (drawn::<P, W>(11, 128, -2.0, 2.0), drawn::<P, W>(12, 128, -2.0, 2.0));
    let function = library.lookup("float_vector_dot").unwrap();
    let arguments = vec![format, list(library, &q), list(library, &k)];
    let (steps, _) = steps_of(library, function, arguments);
    println!("{name} float_vector_dot of 128: {steps}, {:.1} an entry", steps as f64 / 128.0);
    let function = library.lookup("float_vector_dot_exact").unwrap();
    let arguments = vec![format, list(library, &q), list(library, &k)];
    let (steps, term) = steps_of(library, function, arguments);
    let found = Float::<P, W>::decode(library.store(), term).unwrap();
    assert_eq!(found, crate::number::float::specification::dot_exact(&q, &k));
    println!("{name} float_vector_dot_exact of 128: {steps}, {:.1} an entry", steps as f64 / 128.0);
    // Products of a wider spread: magnitudes from 1/64 to 4.
    let spread = |seed: u64| -> Vec<Of<P, W>> {
        drawn::<P, W>(seed, 128, -2.0, 2.0)
            .into_iter()
            .zip(drawn::<P, W>(seed + 1, 128, -6.0, 2.0))
            .map(|(x, e)| x * of::<P, W>(e.to_f64().exp2().max(1.0 / 64.0)))
            .collect()
    };
    let (q, k) = (spread(20), spread(22));
    let arguments = vec![format, list(library, &q), list(library, &k)];
    let (steps, term) = steps_of(library, function, arguments);
    let found = Float::<P, W>::decode(library.store(), term).unwrap();
    assert_eq!(found, crate::number::float::specification::dot_exact(&q, &k));
    println!(
        "{name} float_vector_dot_exact of 128, spread: {steps}, {:.1} an entry",
        steps as f64 / 128.0
    );
    let function = library.lookup("float_vector_dot").unwrap();
    let arguments = vec![format, list(library, &q), list(library, &k)];
    let (steps, _) = steps_of(library, function, arguments);
    println!(
        "{name} float_vector_dot of 128, spread: {steps}, {:.1} an entry",
        steps as f64 / 128.0
    );

    // The same products of significands, exactly, on the accumulator.
    let significands = |numbers: &[Of<P, W>]| -> Vec<Integer> {
        numbers
            .iter()
            .map(|x| match x.parts() {
                crate::number::FloatParts::Finite { negative, significand, .. } => {
                    let magnitude = Integer::from(crate::number::Natural::from(significand));
                    if negative { -magnitude } else { magnitude }
                }
                _ => unreachable!("drawn numbers are normal"),
            })
            .collect()
    };
    let function = library.lookup("accumulator_dot").unwrap();
    let u = List::<Signed>::encode(&significands(&q), library.store_mut()).term();
    let v = List::<Signed>::encode(&significands(&k), library.store_mut()).term();
    let (steps, _) = steps_of(library, function, vec![u, v]);
    println!(
        "{name} accumulator_dot of 128 significands: {steps}, {:.1} an entry",
        steps as f64 / 128.0
    );

    // A head 128 wide over S positions, by the order of the binary32 head,
    // with the exponential given.
    let head = library
        .parse(&format!(
            "λformat matrix_apply. (λadd subtract multiply by. (λsoftmax. λscale. (λover q keys values.
                (λweights. fold_left (λsums wv. wv (λw v. zip_with add sums (map (multiply w) v)))
                                     (map (λy. float_zero) q)
                                     (zip_with pair weights values))
                (softmax (map over (matrix_apply add multiply keys q))))
              (by scale))
              (λz. z nil (λfirst rest.
                (λgreatest. (λexponentials. (λsum. map (by sum) exponentials)
                                            (fold_left add float_zero exponentials))
                            (map (λy. ({exp}) (subtract y greatest)) z))
                (fold_left (λg y. float_less g y y g) first rest))))
            (float_add format) (float_subtract format) (float_multiply format) (float_divide_by format)"
        ))
        .expect("parses");
    let matrix_apply = library.lookup_internal("float", "_float_matrix_apply").unwrap();
    let head = library.store_mut().app_many(head, [format, matrix_apply]);
    // The same head with every score and every entry of the weighted
    // values an exact dot product, rounded once.
    let exact_head = library
        .parse(&format!(
            "λformat step nothing round_state constants round_general. constants format
              (λbp emax emax1 offset lead top half walker dropper bounded.
               (λround subtract by dot. (λsoftmax. λscale. (λover q keys values.
                (λweights. map (round_state round offset)
                  (fold_left (λstates wv. wv (λw v. (λs. zip_with (λstate x. s x state) states v) (step w)))
                             (map (λy. nothing) q)
                             (zip_with pair weights values)))
                (softmax (map over (map (dot q) keys))))
              (by scale))
              (λz. z nil (λfirst rest.
                (λgreatest. (λexponentials. (λsum. map (by sum) exponentials)
                                            (fold_left (float_add format) float_zero exponentials))
                            (map (λy. ({exp}) (subtract y greatest)) z))
                (fold_left (λg y. float_less g y y g) first rest))))
            (round_general bp emax top half) (float_subtract format) (float_divide_by format)
            (float_vector_dot_exact format))"
        ))
        .expect("parses");
    let internal = |name: &str| library.lookup_internal("float", name).expect("defined");
    let helpers = [
        format,
        internal("_float_exact_step"),
        internal("_float_exact_nothing"),
        internal("_float_exact_round"),
        internal("_float_constants"),
        internal("_float_round"),
    ];
    let exact_head = library.store_mut().app_many(exact_head, helpers);
    for positions in [1, 64, 256] {
        let query = drawn::<P, W>(13, 128, -2.0, 2.0);
        let keys: Vec<Vec<Of<P, W>>> =
            (0..positions).map(|u| drawn::<P, W>(100 + u, 128, -2.0, 2.0)).collect();
        let values: Vec<Vec<Of<P, W>>> =
            (0..positions).map(|u| drawn::<P, W>(1_000 + u, 128, -2.0, 2.0)).collect();
        let scale = of::<P, W>(128_f64.sqrt());
        let matrix = |library: &mut Library, rows: &Vec<Vec<Of<P, W>>>| {
            List::<List<Float<P, W>>>::encode(rows, library.store_mut()).term()
        };
        let arguments = vec![
            number(library, scale),
            list(library, &query),
            matrix(library, &keys),
            matrix(library, &values),
        ];
        let (exact, _) = steps_of(library, exact_head, arguments.clone());
        println!(
            "{name} exact head of 128 over {positions}: {exact}, {:.1} a position",
            exact as f64 / positions as f64
        );
        let (steps, _) = steps_of(library, head, arguments);
        println!(
            "{name} head of 128 over {positions}: {steps}, {:.1} a position",
            steps as f64 / positions as f64
        );
    }
}

#[test]
#[ignore = "a measurement: run alone, in release"]
fn probe_bitnet_float_side() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    measure_bitnet::<24, 8>(&mut library, "binary32", "float32_exp");
    measure_bitnet::<53, 11>(&mut library, "binary64", "float64_exp");
    // The binary32 head as the group defines it, beside the one above.
    use crate::encoding::Encoding;
    use crate::typed::{Float, List};
    let head = library.lookup("float32_attention_head").unwrap();
    for positions in [1_u64, 64, 256] {
        let query = drawn::<24, 8>(13, 128, -2.0, 2.0);
        let keys: Vec<Vec<Single>> =
            (0..positions).map(|u| drawn::<24, 8>(100 + u, 128, -2.0, 2.0)).collect();
        let values: Vec<Vec<Single>> =
            (0..positions).map(|u| drawn::<24, 8>(1_000 + u, 128, -2.0, 2.0)).collect();
        let scale = Single::from_f32(128_f32.sqrt());
        let store = library.store_mut();
        let arguments = vec![
            Float::<24, 8>::encode(&scale, store).term(),
            List::<Float<24, 8>>::encode(&query, store).term(),
            List::<List<Float<24, 8>>>::encode(&keys, store).term(),
            List::<List<Float<24, 8>>>::encode(&values, store).term(),
        ];
        let (steps, term) = steps_of(&mut library, head, arguments);
        let found = List::<Float<24, 8>>::decode(library.store(), term).unwrap();
        assert_eq!(found, network::attention_head(scale, &query, &keys, &values));
        println!(
            "float32_attention_head of 128 over {positions}: {steps}, {:.1} a position",
            steps as f64 / positions as f64
        );
    }
    // The exponential of binary32 on arguments of a softmax, at or below zero.
    let exp = library.lookup("float32_exp").unwrap();
    let arguments = drawn::<24, 8>(14, 256, -12.0, 0.0);
    let mut total = 0;
    for x in arguments {
        let x = Float::<24, 8>::encode(&x, library.store_mut()).term();
        total += steps_of(&mut library, exp, vec![x]).0;
    }
    println!("float32_exp: {:.1} an exponential", total as f64 / 256.0);
    // The exponential of binary64 on arguments of a softmax, and on any.
    let exp = library.lookup("float64_exp").unwrap();
    for (range, low, high) in [("softmax", -12.0, 0.0), ("any", -700.0, 700.0)] {
        let arguments = drawn::<53, 11>(15, 256, low, high);
        let mut total = 0;
        for x in arguments {
            let term = Float::<53, 11>::encode(&x, library.store_mut()).term();
            let (steps, result) = steps_of(&mut library, exp, vec![term]);
            assert_eq!(Float::<53, 11>::decode(library.store(), result).unwrap(), x.exp());
            total += steps;
        }
        println!("float64_exp, {range}: {:.1} an exponential", total as f64 / 256.0);
    }
    // The binary64 head as the group defines it.
    let head = library.lookup("float64_attention_head").unwrap();
    for positions in [1_u64, 64, 256] {
        let query = drawn::<53, 11>(13, 128, -2.0, 2.0);
        let keys: Vec<Vec<Floating<53, 11>>> =
            (0..positions).map(|u| drawn::<53, 11>(100 + u, 128, -2.0, 2.0)).collect();
        let values: Vec<Vec<Floating<53, 11>>> =
            (0..positions).map(|u| drawn::<53, 11>(1_000 + u, 128, -2.0, 2.0)).collect();
        let scale = Floating::<53, 11>::from_f64(128_f64.sqrt());
        let store = library.store_mut();
        let arguments = vec![
            Float::<53, 11>::encode(&scale, store).term(),
            List::<Float<53, 11>>::encode(&query, store).term(),
            List::<List<Float<53, 11>>>::encode(&keys, store).term(),
            List::<List<Float<53, 11>>>::encode(&values, store).term(),
        ];
        let (steps, term) = steps_of(&mut library, head, arguments);
        let found = List::<Float<53, 11>>::decode(library.store(), term).unwrap();
        assert_eq!(found, network::attention_head(scale, &query, &keys, &values));
        println!(
            "float64_attention_head of 128 over {positions}: {steps}, {:.1} a position",
            steps as f64 / positions as f64
        );
    }
}

#[test]
#[ignore = "a measurement: run alone, in release"]
fn probe_choices_at_vocabulary_lengths() {
    use crate::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
    use crate::encoding::Encoding;
    use crate::typed::{Binary, Church, Float, List, Pair};
    fn measure<const P: usize, const W: usize>(library: &mut Library, name: &str) {
        let table =
            SamplingTable::exponential(TableOptions::DEFAULT, LengthLimit::DEFAULT).unwrap();
        let table_term = table
            .term(library.store_mut(), lambda_term::NodeLimit::UNLIMITED)
            .unwrap()
            .term()
            .term();
        for length in [49_152_usize, 128_256] {
            let logits = drawn::<P, W>(length as u64, length, -10.0, 10.0);
            let encoded = List::<Float<P, W>>::encode(&logits, library.store_mut()).term();
            let argmax = library.lookup("float_vector_argmax").unwrap();
            let (steps, term) = steps_of(library, argmax, vec![encoded]);
            assert_eq!(
                Binary::decode(library.store(), term).unwrap(),
                Natural::from(network::argmax(&logits) as u64)
            );
            println!(
                "{name} float_vector_argmax of {length}: {steps}, {:.1} an entry",
                steps as f64 / length as f64
            );
            let sample = library.lookup("float_sample_logits").unwrap();
            let store = library.store_mut();
            let format = crate::encoding::float::format(P as u64, W as u64, store);
            let eight = Church::encode(&8, store).term();
            let state = Binary::encode(&Natural::from(12_345_u64), store).term();
            let (steps, term) =
                steps_of(library, sample, vec![format, eight, table_term, encoded, state]);
            let drawn = table.draw(&network::fixed_logits(8, &logits), Natural::from(12_345_u64));
            assert_eq!(
                Pair::<Binary, Binary>::decode(library.store(), term).unwrap(),
                (drawn.index, drawn.state)
            );
            println!(
                "{name} float_sample_logits of {length}: {steps}, {:.1} an entry",
                steps as f64 / length as f64
            );
        }
    }
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    measure::<24, 8>(&mut library, "binary32");
    measure::<53, 11>(&mut library, "binary64");
}
