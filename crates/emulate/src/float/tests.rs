//! The operations against arithmetic done by hand, and the forward pass
//! against its own definition written out for one position.

use lambda_library::{Floating, StandardLibrary};
use lambda_reduce::Fuel;

use super::*;
use crate::model::{
    Classifier, Constants, FloatMatrix, FloatModel, FloatWeights, LayerWeights, Shape, Sizes,
    TokenId,
};

#[test]
fn a_dot_product_sums_from_the_first_term() {
    // In f32, 1e8 + 1 − 1e8 is 0 from the left and 1 from the right.
    assert_eq!(dot(&[1e8, 1.0, -1e8], &[1.0, 1.0, 1.0]), 0.0);
    assert_eq!(dot(&[-1e8, 1e8, 1.0], &[1.0, 1.0, 1.0]), 1.0);
    assert_eq!(dot(&[], &[]), 0.0);
}

#[test]
fn normalisation_divides_by_the_root_mean_square() {
    let mut output = [0.0; 2];
    rms_norm(&[3.0, 4.0], &[1.0, 2.0], 0.0, &mut output);
    let rms = (12.5_f32).sqrt();
    assert_eq!(output, [3.0 * (1.0 / rms), 2.0 * (4.0 * (1.0 / rms))]);
}

#[test]
fn rotation_turns_each_pair_by_its_own_angle() {
    let mut vector = [1.0, 0.0, 1.0, 0.0];
    rotate(Mathematics::Host, &mut vector, 4, 1, 10_000.0);
    // Pair 0 turns by one radian, pair 1 by one hundredth of a radian.
    assert_eq!(vector[..2], [1.0_f32.cos(), 1.0_f32.sin()]);
    let angle = rotary_angle(Mathematics::Host, 1, 1, 4, 10_000.0);
    assert_eq!(angle, 1.0 / 100.0_f32);
    assert_eq!(vector[2..], [angle.cos(), angle.sin()]);
    // Position zero leaves everything where it was.
    let mut unturned = [0.5, -2.0];
    rotate(Mathematics::Host, &mut unturned, 2, 0, 10_000.0);
    assert_eq!(unturned, [0.5, -2.0]);
}

#[test]
fn the_softmax_is_shifted_by_its_greatest_entry() {
    let mut entries = [1000.0, 1000.0, 0.0];
    softmax(Mathematics::Host, &mut entries);
    assert_eq!(entries[..2], [0.5, 0.5]);
    assert_eq!(entries[2], 0.0);
    let mut none: [f32; 0] = [];
    softmax(Mathematics::Host, &mut none);
}

#[test]
fn the_gated_unit_is_silu_times_up() {
    let mut gate = [0.0, 2.0];
    gated(Mathematics::Host, &mut gate, &[5.0, 3.0]);
    assert_eq!(gate, [0.0, 2.0 * (1.0 / (1.0 + (-2.0_f32).exp())) * 3.0]);
}

#[test]
fn the_greatest_entry_is_the_first_of_several() {
    assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), Some(1));
    assert_eq!(argmax(&[]), None);
}

/// A model of width two, one head, one layer, three tokens, two
/// positions, with every matrix the identity or a multiple of it.
fn small() -> FloatModel {
    let shape = Shape::new(Sizes {
        width: 2,
        hidden: 2,
        layers: 1,
        heads: 1,
        key_value_heads: 1,
        vocabulary: 3,
        context: 2,
    })
    .expect("fits");
    let identity = || FloatMatrix::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]).expect("2 × 2");
    let weights = FloatWeights {
        embedding: FloatMatrix::new(3, 2, vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]).expect("3 × 2"),
        layers: vec![LayerWeights {
            attention_norm: vec![1.0, 1.0],
            query: identity(),
            key: identity(),
            value: identity(),
            output: identity(),
            feed_forward_norm: vec![1.0, 1.0],
            gate: identity(),
            up: identity(),
            down: identity(),
        }],
        final_norm: vec![1.0, 1.0],
        classifier: Classifier::Tied,
    };
    FloatModel::new(shape, Constants { norm_epsilon: 0.0, rotary_base: 10_000.0 }, weights)
        .expect("weights that fit")
}

#[test]
fn the_first_position_follows_the_documented_order() {
    let model = small();
    let mut forward = FloatForward::new(&model);
    let logits = forward.step(TokenId::new(0)).expect("a token of the model").to_vec();
    // By hand: the stream is (1, 0); normalised (√2, 0); the query, key
    // and value are that, unturned at position 0; one position, so the
    // head receives its value; the stream becomes (1 + √2, 0).
    let sqrt2 = 1.0 / (0.5_f32).sqrt();
    let mut stream = [1.0 + sqrt2, 0.0];
    let normalised = [1.0 / ((stream[0] * stream[0]) / 2.0).sqrt() * stream[0], 0.0];
    let silu = normalised[0] * (1.0 / (1.0 + (-normalised[0]).exp()));
    stream[0] += silu * normalised[0];
    let last = 1.0 / ((stream[0] * stream[0]) / 2.0).sqrt() * stream[0];
    assert_eq!(logits, [last, 0.0, last]);
    assert_eq!(forward.position().0, 1);
}

#[test]
fn a_step_past_the_vocabulary_or_the_context_changes_nothing() {
    let model = small();
    let mut forward = FloatForward::new(&model);
    assert_eq!(
        forward.step(TokenId::new(3)).map(<[f32]>::to_vec),
        Err(ForwardError::TokenOutOfRange { token: TokenId::new(3), vocabulary: 3 })
    );
    let first = forward.step(TokenId::new(1)).expect("in range").to_vec();
    forward.step(TokenId::new(2)).expect("in range");
    assert_eq!(
        forward.step(TokenId::new(0)).map(<[f32]>::to_vec),
        Err(ForwardError::ContextFull { context: 2 })
    );
    forward.reset();
    assert_eq!(forward.step(TokenId::new(1)).expect("in range"), first);
}

#[test]
fn the_two_mathematics_differ_by_at_most_a_unit_in_the_last_place() {
    let ulps =
        |a: f32, b: f32| (i64::from(a.to_bits() as i32) - i64::from(b.to_bits() as i32)).abs();
    for step in 0..2_000 {
        let x = (step as f32 - 1_000.0) / 37.0;
        let (host, double) = (Mathematics::Host, Mathematics::Double);
        assert!(ulps(host.exp(x), double.exp(x)) <= 1, "exp {x}");
        assert!(ulps(host.cos(x), double.cos(x)) <= 1, "cos {x}");
        assert!(ulps(host.sin(x), double.sin(x)) <= 1, "sin {x}");
        let exponent = step as f32 / 2_000.0;
        assert!(ulps(host.power(10_000.0, exponent), double.power(10_000.0, exponent)) <= 1);
    }
    assert_eq!("double".parse(), Ok(Mathematics::Double));
    assert_eq!(Mathematics::ALL.map(Mathematics::name), ["host", "double", "defined"]);
}

#[test]
fn the_defined_exponential_is_the_terms_and_near_the_correctly_rounded_one() {
    let ulps =
        |a: f32, b: f32| (i64::from(a.to_bits() as i32) - i64::from(b.to_bits() as i32)).abs();
    let (defined, double) = (Mathematics::Defined, Mathematics::Double);
    for step in 0..2_000 {
        let x = (step as f32 - 1_500.0) / 37.0;
        assert!(ulps(defined.exp(x), double.exp(x)) <= 3, "exp {x}");
        // The rotary angles' functions are the host's.
        assert_eq!(defined.cos(x).to_bits(), Mathematics::Host.cos(x).to_bits());
        assert_eq!(defined.sin(x).to_bits(), Mathematics::Host.sin(x).to_bits());
        let exponent = step as f32 / 2_000.0;
        let power = |mathematics: Mathematics| mathematics.power(10_000.0, exponent).to_bits();
        assert_eq!(power(defined), power(Mathematics::Host));
    }
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let exp = components.float.elementary.exp();
    for x in [-20.0_f32, -1.5, -0.0, 0.25, 3.0, -100.0] {
        let term = exp.apply_to(Floating::from_f32(x), library.store_mut());
        let reduced = library.evaluate(term.term(), Fuel::DEFAULT).expect("a float");
        assert_eq!(reduced.to_f32().to_bits(), defined.exp(x).to_bits(), "exp {x}");
    }
}

/// The largest difference between `wide` and `narrow`, entry by entry.
fn largest_gap(wide: &[f64], narrow: &[f32]) -> f64 {
    wide.iter().zip(narrow).map(|(w, &n)| (w - f64::from(n)).abs()).fold(0.0, f64::max)
}

#[test]
fn the_double_pass_is_the_float_pass_but_for_its_rounding() {
    let model = crate::testing::random_model(5);
    let mut narrow = FloatForward::new_with(&model, Mathematics::Double);
    let mut wide = DoubleForward::new(&model, Rounding::Double);
    let mut single_norms = DoubleForward::new(&model, Rounding::SingleNorms);
    let mut results_only = DoubleForward::new(&model, Rounding::SingleResults);
    for token in [3, 11, 7, 3, 19].map(TokenId::new) {
        let narrow = narrow.step(token).expect("a step").to_vec();
        let wide = wide.step(token).expect("a step").to_vec();
        let single = single_norms.step(token).expect("a step").to_vec();
        // The rounding of binary32 moves the scores, a little.
        let gap = largest_gap(&wide, &narrow);
        assert!(0.0 < gap && gap < 1e-4, "{gap}");
        // Normalising in binary32 moves them by about as much.
        let norms = wide.iter().zip(&single).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(0.0 < norms && norms < 1e-4, "{norms}");
        // Rounding every result to binary32 but no partial sum is neither
        // width, and as close to the float pass.
        let results = results_only.step(token).expect("a step").to_vec();
        let rounded = largest_gap(&results, &narrow);
        let from_wide = results.iter().zip(&wide).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(0.0 < rounded && rounded < 1e-4 && 0.0 < from_wide, "{rounded} {from_wide}");
        let best = |scores: &[f64]| {
            let narrowed: Vec<f32> = scores.iter().map(|&x| x as f32).collect();
            argmax(&narrowed)
        };
        assert_eq!(best(&wide), argmax(&narrow));
    }
}

#[test]
fn the_double_pass_refuses_what_the_float_pass_refuses() {
    let model = crate::testing::random_model(5);
    let mut wide = DoubleForward::new(&model, Rounding::Double);
    let token = TokenId::new(20);
    assert_eq!(
        wide.step(token).map(|_| ()),
        Err(ForwardError::TokenOutOfRange { token, vocabulary: 20 })
    );
    for _ in 0..12 {
        wide.step(TokenId::new(1)).expect("within the context");
    }
    assert_eq!(
        wide.step(TokenId::new(1)).map(|_| ()),
        Err(ForwardError::ContextFull { context: 12 })
    );
}

/// The bits of every score.
fn score_bits(scores: &[f32]) -> Vec<u32> {
    scores.iter().map(|score| score.to_bits()).collect()
}

#[test]
fn the_pass_as_the_librarys_components_agrees_with_the_defined_pass_to_the_bit() {
    use lambda_library::evaluation::Native;
    let model = crate::testing::random_model(5);
    let held = HeldFloatModel::new(&model);
    let mut components = FloatComponentForward::new(&held);
    let mut pass = FloatForward::new_with(&model, Mathematics::Defined);
    for token in [3, 1, 4, 1, 5, 9] {
        let token = TokenId::new(token);
        let expected = score_bits(pass.step(token).expect("a step"));
        let scores = components.step_with(&mut Native, token).expect("a step");
        assert_eq!(score_bits(&scores), expected);
    }
    components.reset();
    assert_eq!(components.position(), 0);
    let mut again = FloatForward::new_with(&model, Mathematics::Defined);
    let expected = score_bits(again.step(TokenId::new(7)).expect("a step"));
    assert_eq!(
        score_bits(&components.step_with(&mut Native, TokenId::new(7)).expect("a step")),
        expected
    );
    let past = TokenId::new(20);
    assert!(matches!(
        components.step_with(&mut Native, past),
        Err(lambda_library::components::model::llama::StepError::Forward(_))
    ));
}

#[test]
fn every_vector_operation_of_the_pass_reduced_as_its_term_agrees_with_it() {
    use lambda_library::evaluation::{Stage, Staged};
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let model = crate::testing::random_model(5);
    let held = HeldFloatModel::new(&model);
    let mut components = FloatComponentForward::new(&held);
    let mut pass = FloatForward::new_with(&model, Mathematics::Defined);
    let policy: crate::run::ComponentPolicy =
        "native,float_rms_norm=compare,float_rotate=compare,float32_attention_head=compare,float_vector_add=compare,float32_gated_unit=compare"
            .parse()
            .expect("a policy");
    let journal = crate::run::journal::Journal::new(lambda_syntax::graph::ByteLimit::DEFAULT);
    let mut staged = Staged::with_observer(&mut library, policy, journal, Fuel::UNLIMITED);
    for token in [3, 1] {
        let token = TokenId::new(token);
        let expected = score_bits(pass.step(token).expect("a step"));
        let scores = components.step_with(&mut staged, token).expect("agrees");
        assert_eq!(score_bits(&scores), expected);
    }
    let journal = staged.into_observer();
    let compared = journal.entries().iter().filter(|entry| entry.stage == Stage::Compare);
    let reduced: Vec<u64> =
        compared.map(|entry| entry.cost_in_run.expect("reduced").beta_steps).collect();
    // Two normalisations, two rotations, four heads, two residual sums
    // and a gated unit a block, and the final normalisation.
    assert_eq!(reduced.len(), 2 * (2 * (2 + 2 + 4 + 2 + 1) + 1));
    assert!(reduced.iter().all(|&beta_steps| beta_steps > 0));
}
