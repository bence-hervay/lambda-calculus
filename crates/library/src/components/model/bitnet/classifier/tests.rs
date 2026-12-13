use super::rows::power_of_two;
use super::scores::{best, float_score};
use super::*;
use crate::components::model::bitnet::embedding::{Bfloat16, Embedding, EmbeddingError};
use crate::number::{Floating, Integer, Natural};

fn bfloat(x: f64) -> Bfloat16 {
    Floating::<53, 11>::from_f64(x).convert::<8, 8>()
}

fn embedding(rows: &[&[f64]]) -> Embedding {
    Embedding::new(rows.iter().map(|row| row.iter().map(|&x| bfloat(x)).collect()))
        .expect("rows of one length")
}

/// A generator of numbers from −1 to 1.
struct Draw(u64);

impl Draw {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        #[allow(clippy::cast_precision_loss)]
        let unit = (self.0 >> 11) as f64 / (1_u64 << 53) as f64;
        2.0 * unit - 1.0
    }
}

/// Forty rows of 48 at scales from `2^−3` to `2^−8`, row 7 of zeros and
/// row 30 the same as row 12; and a stream from −3 to 3.
fn drawn(seed: u64) -> (Embedding, Vec<f64>) {
    let mut draw = Draw(seed);
    let mut rows: Vec<Vec<f64>> = (0..40)
        .map(|row| {
            let scale = power_of_two(-3 - row % 6);
            (0..48).map(|_| draw.next() * scale).collect()
        })
        .collect();
    rows[7] = vec![0.0; 48];
    rows[30] = rows[12].clone();
    let stream = (0..48).map(|_| 3.0 * draw.next()).collect();
    let rows: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
    (embedding(&rows), stream)
}

fn in_format<const P: usize, const W: usize>(stream: &[f64]) -> Vec<Floating<P, W>> {
    stream.iter().map(|&x| Floating::<53, 11>::from_f64(x).convert::<P, W>()).collect()
}

/// `2 x · 2^shift` as a comparison with `integer`: whether `integer` is
/// below, at or above it, `x` a binary64.
fn compare_doubled(integer: &Integer, x: f64, shift: i32) -> std::cmp::Ordering {
    let bits = x.to_bits();
    let biased = i32::try_from((bits >> 52) & 0x7ff).expect("eleven bits");
    let fraction = bits & ((1 << 52) - 1);
    let (significand, exponent) =
        if biased == 0 { (fraction, -1074) } else { (fraction | 1 << 52, biased - 1075) };
    let magnitude = Integer::from(Natural::from(significand));
    let value = if x < 0.0 { -magnitude } else { magnitude };
    let places = exponent + 1 + shift;
    if places >= 0 {
        integer.cmp(&value.shift_left(u64::try_from(places).expect("at least zero")))
    } else {
        integer.shift_left(u64::try_from(-places).expect("above zero")).cmp(&value)
    }
}

fn the_bound_holds_and_the_best_is_found<const P: usize, const W: usize>(seed: u64) {
    let (embedding, stream) = drawn(seed);
    let stream = in_format::<P, W>(&stream);
    let classifier =
        Classifier::<P, W>::new(&embedding, ClassifyOptions::DEFAULT).expect("a classifier");
    let integers = classifier.stream(&stream);
    let widening = classifier.bounds().widening(&integers);
    let shift = i32::try_from(ClassifyOptions::DEFAULT.fraction).expect("ten")
        - classifier.rows().lowest_scale();
    let all: Vec<Floating<P, W>> =
        (0..embedding.rows()).map(|token| float_score(&embedding, token, &stream)).collect();
    for (token, score) in all.iter().enumerate() {
        let (lower, upper) =
            classifier.bounds().ends(token, &classifier.score(token, &integers), &widening);
        assert!(compare_doubled(&lower, score.to_f64(), shift).is_le(), "below row {token}");
        assert!(compare_doubled(&upper, score.to_f64(), shift).is_ge(), "above row {token}");
    }
    let classification = classifier.classify(&embedding, &stream);
    assert_eq!(classification.token, best(&all), "{}", Floating::<P, W>::NAME);
    let greatest = all[best(&all)];
    for (token, score) in all.iter().enumerate() {
        if score.compare(greatest) == Some(std::cmp::Ordering::Equal) {
            assert!(classification.candidates.contains(&token), "a best token is a candidate");
        }
    }
    let scores: Vec<Floating<P, W>> =
        classification.candidates.iter().map(|&token| all[token]).collect();
    assert_eq!(classification.scores, scores);
}

#[test]
fn the_first_pass_bounds_every_score_and_the_second_finds_the_best_of_all() {
    for seed in 1..=6 {
        the_bound_holds_and_the_best_is_found::<53, 11>(seed);
        the_bound_holds_and_the_best_is_found::<24, 8>(seed);
        the_bound_holds_and_the_best_is_found::<11, 8>(seed);
    }
}

#[test]
fn a_row_takes_its_width_at_the_least_scale_and_a_row_of_zeros_the_least_of_all() {
    // 0.75 · 2^3 = 6 takes three bits; 31/32 · 2^3 rounds to 8, which
    // does not, so that row is held at 2^−2.
    let embedding = embedding(&[&[0.75, -0.5, 0.125], &[0.968_75, 0.0, 0.0], &[0.0, 0.0, 0.0]]);
    let rows = ScaledRows::new(&embedding, 3);
    let [first, second, zeros] = rows.rows() else { panic!("three rows") };
    assert_eq!((first.weights(), first.scale(), first.magnitude()), (&[6, -4, 1][..], -3, 11));
    assert_eq!((second.weights(), second.scale(), second.magnitude()), (&[4, 0, 0][..], -2, 4));
    assert_eq!((zeros.weights(), zeros.scale(), zeros.magnitude()), (&[0, 0, 0][..], -3, 0));
    assert_eq!((rows.lowest_scale(), rows.largest_magnitude()), (-3, 11));
}

#[test]
fn equal_best_scores_choose_the_first_and_a_clear_best_leaves_few_candidates() {
    let (embedding, _) = drawn(9);
    // A stream along row 12, which row 30 repeats.
    let stream: Vec<f64> = embedding.row(12).iter().map(|weight| weight.to_f64() * 64.0).collect();
    let stream = in_format::<53, 11>(&stream);
    let classifier = Classifier::<53, 11>::new(&embedding, ClassifyOptions::DEFAULT).unwrap();
    let classification = classifier.classify(&embedding, &stream);
    assert_eq!(classification.token, 12);
    assert!(classification.candidates.contains(&30));
    assert!(classification.candidates.len() < 10, "{:?}", classification.candidates);
}

#[test]
fn a_classifier_out_of_its_ranges_is_refused_with_what_was_asked() {
    let (embedding, _) = drawn(3);
    let with = |weight_width, fraction| ClassifyOptions { weight_width, fraction };
    let refused = |options| Classifier::<53, 11>::new(&embedding, options).unwrap_err();
    assert_eq!(refused(with(0, 10)), ClassifierError::WeightWidth { asked: 0 });
    assert_eq!(refused(with(16, 10)), ClassifierError::WeightWidth { asked: 16 });
    assert!(Classifier::<53, 11>::new(&embedding, with(15, 30)).is_ok());
    assert_eq!(refused(with(8, 31)), ClassifierError::Fraction { asked: 31 });
    assert_eq!(
        Classifier::<11, 5>::new(&embedding, ClassifyOptions::DEFAULT).unwrap_err(),
        ClassifierError::Format { precision: 11, exponent: 5 }
    );
    assert_eq!(
        Classifier::<7, 8>::new(&embedding, ClassifyOptions::DEFAULT).unwrap_err(),
        ClassifierError::Format { precision: 7, exponent: 8 }
    );
    // Eleven bits bound the rounding of rows of 2^9.
    let row = |length| Embedding::new([vec![bfloat(0.5); length]]).unwrap();
    assert!(Classifier::<11, 8>::new(&row(512), ClassifyOptions::DEFAULT).is_ok());
    assert_eq!(
        Classifier::<11, 8>::new(&row(513), ClassifyOptions::DEFAULT).unwrap_err(),
        ClassifierError::Columns { columns: 513, maximum: 512 }
    );
    assert_eq!(
        ClassifierError::Columns { columns: 513, maximum: 512 }.to_string(),
        "rows of 513 numbers; the format's rounding is bounded for at most 512"
    );
    assert_eq!(
        ClassifierError::WeightWidth { asked: 16 }.to_string(),
        "a weight of 16 bits; a classifier takes 1 to 15"
    );
    assert_eq!(
        ClassifierError::Fraction { asked: 31 }.to_string(),
        "31 fractional bits; a classifier takes at most 30"
    );
    assert!(ClassifierError::Format { precision: 11, exponent: 5 }.to_string().contains("11 bits"));
}

#[test]
fn an_embedding_keeps_its_rows_and_refuses_none_or_ragged_ones() {
    let table = embedding(&[&[1.0, -0.5], &[0.25, 3.0], &[0.0, -0.0]]);
    assert_eq!((table.rows(), table.columns()), (3, 2));
    assert_eq!(table.row(1), vec![bfloat(0.25), bfloat(3.0)]);
    assert_eq!(table.row(2)[1].to_bits(), bfloat(-0.0).to_bits());
    assert_eq!(format!("{table:?}"), "Embedding(3 × 2)");
    assert_eq!(Embedding::new(Vec::<Vec<Bfloat16>>::new()), Err(EmbeddingError::NoRows));
    let ragged = Embedding::new([vec![bfloat(1.0); 2], vec![bfloat(1.0); 3]]);
    assert_eq!(ragged, Err(EmbeddingError::Ragged { row: 1, length: 3, columns: 2 }));
    assert_eq!(
        EmbeddingError::Ragged { row: 1, length: 3, columns: 2 }.to_string(),
        "row 1 of an embedding has 3 numbers where the first has 2"
    );
    assert_eq!(EmbeddingError::NoRows.to_string(), "an embedding has no rows");
}

#[test]
#[should_panic(expected = "row 3 of an embedding of 3 rows")]
fn a_row_past_the_embedding_is_a_broken_contract() {
    let _ = embedding(&[&[1.0], &[2.0], &[3.0]]).row(3);
}
