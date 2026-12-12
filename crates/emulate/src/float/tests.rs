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
