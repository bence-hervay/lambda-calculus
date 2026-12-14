use std::fmt::Debug;

use lambda_reduce::Fuel;

use super::*;
use crate::StandardLibrary;
use crate::evaluation::{
    Component, ComponentIdentity, Evaluator, Held, HeldName, Kept, Output, Passed, SharedValue,
    Stage, Staged, TermCell, native,
};
use crate::library::Library;
use crate::number::float::{network, specification};
use crate::number::{Floating, Integer, Natural};

type Single = Floating<24, 8>;
type Double = Floating<53, 11>;
type Narrow = Floating<8, 8>;
type Small = Floating<4, 4>;

/// Enough for the largest application here, a matrix of 64 rows of 64.
const FUEL: Fuel = Fuel::steps(1_000_000_000);

/// `C` on `arguments` natively, reduced and compared, and by its parts,
/// each part reduced and compared: all three the same.
fn agrees<'a, C: Component>(library: &mut Library, arguments: Passed<'a, C>) -> Output<C>
where
    Passed<'a, C>: Copy,
    Output<C>: PartialEq + Debug,
{
    let expected = native::<C>(arguments);
    let mut compared = Staged::new(library, |_: &ComponentIdentity| Stage::Compare, FUEL);
    assert_eq!(compared.apply::<C>(arguments).as_ref(), Ok(&expected), "{} reduced", C::NAME);
    let by_parts = |component: &ComponentIdentity| {
        if component.name == C::NAME { Stage::Descend } else { Stage::Compare }
    };
    let mut descended = Staged::new(library, by_parts, FUEL);
    assert_eq!(descended.apply::<C>(arguments).as_ref(), Ok(&expected), "{} by parts", C::NAME);
    expected
}

/// `count` numbers between −2 and 2 from `seed`, as activations are, by a
/// fixed generator (xorshift).
fn activations(seed: u64, count: usize) -> Vec<Single> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = f64::from(u32::try_from(state >> 40).expect("24 bits")) / f64::from(1 << 24);
            Floating::from_f32((4.0 * unit - 2.0) as f32)
        })
        .collect()
}

/// `count` weights of bfloat16 between −1/2 and 1/2 from `seed`: the top
/// sixteen bits of numbers of binary32.
fn narrow_weights(seed: u64, count: usize) -> Vec<Narrow> {
    activations(seed, count)
        .into_iter()
        .map(|x| {
            let quarter = Floating::from_f32(x.to_f32() / 4.0);
            Floating::from_bits(quarter.to_bits() >> 16).expect("sixteen bits fit")
        })
        .collect()
}

/// A held matrix of `rows` rows of `columns` from `seed`.
fn matrix(seed: u64, rows: usize, columns: usize) -> Held<Vec<Vec<Single>>> {
    let rows = (0..rows).map(|row| activations(seed + row as u64, columns)).collect();
    Held::new(HeldName::new("matrix"), rows)
}

/// A held matrix of bfloat16 weights.
fn narrow_matrix(seed: u64, rows: usize, columns: usize) -> Held<Vec<Vec<Narrow>>> {
    let rows = (0..rows).map(|row| narrow_weights(seed + row as u64, columns)).collect();
    Held::new(HeldName::new("narrow matrix"), rows)
}

/// `count` kept rows of `width` from `seed`.
fn kept(seed: u64, count: usize, width: usize) -> Kept<Vec<Single>> {
    let rows = (0..count).map(|row| activations(seed + row as u64, width)).collect();
    Kept::with_entries(HeldName::new("cache"), rows)
}

/// `count` numbers of binary64 between −2 and 2 from `seed`, with every
/// bit of their significands random.
fn doubles(seed: u64, count: usize) -> Vec<Double> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
            Floating::from_f64(4.0 * unit - 2.0)
        })
        .collect()
}

/// The rotary table of `pairs` pairs at `position` for the base `theta`:
/// the cosine and sine of every pair's angle, as the host computes them.
fn rotary(pairs: usize, position: u32, theta: f64) -> Held<Vec<(Single, Single)>> {
    let turns = (0..pairs)
        .map(|pair| {
            let exponent = f64::from(u32::try_from(2 * pair).expect("few pairs"))
                / f64::from(u32::try_from(2 * pairs).expect("few pairs"));
            let angle = f64::from(position) / theta.powf(exponent);
            (Floating::from_f32(angle.cos() as f32), Floating::from_f32(angle.sin() as f32))
        })
        .collect();
    Held::new(HeldName::new("rotary table"), turns)
}

/// The widened matrix, as binary32.
fn widened(matrix: &[Vec<Narrow>]) -> Vec<Vec<Single>> {
    matrix
        .iter()
        .map(|row| row.iter().map(|&w| specification::convert::<8, 8, 24, 8>(w)).collect())
        .collect()
}

#[test]
fn every_scalar_agrees_with_its_term_on_every_kind_of_number() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let number = Single::from_f32;
    let numbers = [
        number(1.5),
        number(-0.0),
        number(3.0e-39),
        number(f32::MAX),
        number(f32::INFINITY),
        number(f32::NAN),
        number(-7.25),
    ];
    let narrow = [0x3FC0, 0x8000, 0x0001, 0x7F7F, 0xFF80, 0x7FC0, 0xC0E8]
        .map(|bits| Narrow::from_bits(bits).expect("sixteen bits fit"));
    for (&x, (&y, &w)) in numbers.iter().zip(numbers.iter().rev().zip(&narrow)) {
        agrees::<Add<24, 8>>(&mut library, (&(), &x, &y));
        agrees::<Subtract<24, 8>>(&mut library, (&(), &x, &y));
        agrees::<Multiply<24, 8>>(&mut library, (&(), &x, &y));
        agrees::<MultiplyWidened<8, 24, 8>>(&mut library, (&(), &(), &x, &w));
        agrees::<Divide<24, 8>>(&mut library, (&(), &x, &y));
        agrees::<SquareRoot<24, 8>>(&mut library, (&(), &x));
        agrees::<Exponential<24, 8>>(&mut library, (&x,));
        agrees::<Silu>(&mut library, (&x,));
        let turn = (y, specification::convert::<8, 8, 24, 8>(w));
        let cell = TermCell::new();
        let shared = SharedValue::new(&turn, &cell);
        let turned = agrees::<Turn<24, 8>>(&mut library, (&(), shared, &x, &y));
        assert_eq!(turned, network::turn(turn, x, y));
        agrees::<Maximum<24, 8>>(&mut library, (&x, &y));
        agrees::<SquaredRectifier<24, 8>>(&mut library, (&(), &x));
        agrees::<SquaredRectifier<24, 8>>(&mut library, (&(), &-x));
        agrees::<ToIntegerSaturated<24, 8>>(&mut library, (&(), &8, &x));
        agrees::<ToIntegerSaturated<24, 8>>(&mut library, (&(), &32, &y));
        agrees::<Widen<8, 8, 24, 8>>(&mut library, (&(), &(), &w));
        agrees::<Convert<24, 8, 8, 8>>(&mut library, (&(), &(), &x));
        agrees::<Convert<24, 8, 11, 5>>(&mut library, (&(), &(), &x));
    }
    for integer in [0, 1, -127, 1 << 24, (1 << 24) + 1, -(1 << 40) - 3] {
        agrees::<FromInteger<24, 8>>(&mut library, (&(), &Integer::from(integer)));
    }
}

#[test]
fn at_the_widths_of_bitnet_its_pieces_agree_with_their_terms_and_parts() {
    // BitNet b1.58 2B4T: a width of 2,560 and a hidden layer of 6,912; here
    // a slice of each, the cost of every entry being the same.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let stream = activations(110, 256);
    let floor = Single::from_f32(1.0e-5);
    let largest = agrees::<LargestMagnitude<24, 8>>(&mut library, (&stream,));
    assert_eq!(largest, network::largest_magnitude(&stream));
    let quantised = agrees::<Quantize<24, 8>>(&mut library, (&(), &8, &floor, &stream));
    assert_eq!(quantised, network::quantize(8, floor, &stream));
    assert!(quantised.1.iter().any(|integer| *integer == 127));
    let (gate, up) = (activations(120, 64), activations(121, 64));
    let gated = agrees::<SquaredGated<24, 8>>(&mut library, (&(), &gate, &up));
    assert_eq!(gated, network::squared_gated_unit(&gate, &up));
    // Sums of a row of ternary weights times activations of eight bits.
    let sums: Vec<Integer> =
        quantised.1.windows(5).map(|five| five.iter().cloned().sum()).collect();
    let weight_scale = Single::from_f32(0.0213);
    let numbers =
        agrees::<Dequantize<24, 8>>(&mut library, (&(), &weight_scale, &quantised.0, &sums));
    assert_eq!(numbers, network::dequantize(weight_scale, quantised.0, &sums));
}

#[test]
fn the_choices_of_a_token_agree_with_their_terms() {
    use crate::components::control::sample::{LengthLimit, SamplingTable, TableOptions};
    use crate::evaluation::HeldTerm;
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let mut logits = activations(130, 300);
    logits[17] = Single::from_f32(9.5);
    logits[211] = Single::from_f32(9.5);
    let chosen = agrees::<Choose<24, 8>>(&mut library, (&logits,));
    assert_eq!(chosen.index(), 17);
    logits[250] = Single::NAN;
    assert_eq!(agrees::<Choose<24, 8>>(&mut library, (&logits,)).index(), 250);
    logits[250] = Single::from_f32(1.0);

    let options = TableOptions { temperature: 0.7, ..TableOptions::DEFAULT };
    let table = SamplingTable::exponential(options, LengthLimit::DEFAULT).expect("a short table");
    let store = library.store_mut();
    let term = table.term(store, lambda_term::NodeLimit::UNLIMITED).expect("no limit").term();
    let held = HeldTerm::new(Held::new(HeldName::new("table"), table), term, store);
    let mut state = Natural::from(42_u64);
    for _ in 0..3 {
        let (index, next) =
            agrees::<Sample<24, 8>>(&mut library, (&(), &8, &held, &logits, &state));
        let integers = network::fixed_logits(8, &logits);
        let drawn = held.value().draw(&integers, state.clone());
        assert_eq!((index, next.clone()), (drawn.index, drawn.state));
        state = next;
    }
}

#[test]
fn at_the_sizes_of_stories260k_every_component_agrees_with_its_term_and_its_parts() {
    // stories260K: a width of 64, heads of 8, a hidden layer of 172.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let (width, head_width, hidden) = (64, 8, 172);
    let stream = activations(1, width);
    let row = activations(2, width);
    let cells = [TermCell::new(), TermCell::new(), TermCell::new()];
    let (shared_row, shared_stream) =
        (SharedValue::new(&row, &cells[0]), SharedValue::new(&stream, &cells[1]));
    let dot = agrees::<Dot<24, 8>>(&mut library, (&(), shared_row, shared_stream));
    assert_eq!(dot, Floating::dot(&row, &stream));
    let narrow_row = narrow_weights(3, width);
    let widened_row = widened(std::slice::from_ref(&narrow_row)).remove(0);
    let shared_narrow = SharedValue::new(&narrow_row, &cells[2]);
    let dot =
        agrees::<DotWidened<8, 24, 8>>(&mut library, (&(), &(), shared_narrow, shared_stream));
    assert_eq!(dot, Floating::dot(&widened_row, &stream));

    let query = matrix(10, width, width);
    let product = agrees::<Apply<24, 8>>(&mut library, (&(), &query, &stream));
    let expected: Vec<Single> =
        query.value().iter().map(|row| Floating::dot(row, &stream)).collect();
    assert_eq!(product, expected);
    let narrow = narrow_matrix(20, width, width);
    let widened_product =
        agrees::<ApplyWidened<8, 24, 8>>(&mut library, (&(), &(), &narrow, &stream));
    let expected: Vec<Single> =
        widened(narrow.value()).iter().map(|row| Floating::dot(row, &stream)).collect();
    assert_eq!(widened_product, expected);

    let sum = agrees::<Residual<24, 8>>(&mut library, (&(), &stream, &product));
    assert_eq!(sum, network::vector_add(&stream, &product));
    let gains = Held::new(HeldName::new("gains"), activations(30, width));
    let epsilon = Single::from_f32(1.0e-5);
    let normalised = agrees::<Normalise<24, 8>>(&mut library, (&(), &epsilon, &gains, &stream));
    assert_eq!(normalised, network::rms_norm(epsilon, gains.value(), &stream));
    let table = rotary(head_width / 2, 5, 10_000.0);
    let turned = agrees::<Rotate<24, 8>>(&mut library, (&(), &table, &product));
    assert_eq!(turned, network::rotate(table.value(), &product));
    let scores = activations(40, 16);
    let weights = agrees::<Softmax<24, 8>>(&mut library, (&scores,));
    assert_eq!(weights, network::softmax(&scores));
    let (gate, up) = (activations(50, hidden), activations(51, hidden));
    let gated = agrees::<Gated>(&mut library, (&gate, &up));
    assert_eq!(gated, network::gated_unit(&gate, &up));

    let head = activations(60, head_width);
    let (keys, values) = (kept(100, 16, head_width), kept(200, 16, head_width));
    let scale = Single::from_f32(8.0_f32.sqrt());
    let received = agrees::<Attend<24, 8>>(&mut library, (&scale, &head, &keys, &values));
    assert_eq!(received, network::attention_head(scale, &head, keys.entries(), values.entries()));
}

#[test]
fn at_the_sizes_of_smollm2_its_pieces_agree_with_their_terms_and_parts() {
    // SmolLM2-135M: a width of 576, nine heads of 64, weights of bfloat16.
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let (width, head_width) = (576, 64);
    let stream = activations(70, width);
    let narrow = narrow_matrix(80, 4, width);
    let product = agrees::<ApplyWidened<8, 24, 8>>(&mut library, (&(), &(), &narrow, &stream));
    let expected: Vec<Single> =
        widened(narrow.value()).iter().map(|row| Floating::dot(row, &stream)).collect();
    assert_eq!(product, expected);
    let gains = Held::new(HeldName::new("gains"), activations(90, width));
    let epsilon = Single::from_f32(1.0e-5);
    let normalised = agrees::<Normalise<24, 8>>(&mut library, (&(), &epsilon, &gains, &stream));
    assert_eq!(normalised, network::rms_norm(epsilon, gains.value(), &stream));
    let table = rotary(head_width / 2, 15, 100_000.0);
    let turned = agrees::<Rotate<24, 8>>(&mut library, (&(), &table, &stream));
    assert_eq!(turned, network::rotate(table.value(), &stream));
    let head = activations(100, head_width);
    let (keys, values) = (kept(300, 16, head_width), kept(400, 16, head_width));
    let scale = Single::from_f32(8.0);
    let received = agrees::<Attend<24, 8>>(&mut library, (&scale, &head, &keys, &values));
    assert_eq!(received, network::attention_head(scale, &head, keys.entries(), values.entries()));
}

#[test]
fn in_binary64_the_exponential_softmax_and_head_agree_with_their_terms_and_parts() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let number = Double::from_f64;
    let numbers = [
        number(1.5),
        number(-0.0),
        number(5.0e-324),
        number(f64::MAX),
        number(f64::NEG_INFINITY),
        number(f64::NAN),
        number(-7.25),
        number(-745.0),
        number(709.7),
    ];
    for x in numbers {
        assert_eq!(agrees::<Exponential<53, 11>>(&mut library, (&x,)), x.exp());
    }
    // Scores spread as attention's are, a few far below the greatest.
    let scores: Vec<Double> = doubles(40, 16).into_iter().map(|x| x * number(12.0)).collect();
    let weights = agrees::<Softmax<53, 11>>(&mut library, (&scores,));
    assert_eq!(weights, network::softmax(&scores));
    let width = 8;
    let head = doubles(60, width);
    let rows = |seed: u64| (0..16).map(|row| doubles(seed + row, width)).collect();
    let keys = Kept::with_entries(HeldName::new("keys"), rows(100));
    let values = Kept::with_entries(HeldName::new("values"), rows(200));
    let scale = number(8.0_f64.sqrt());
    let received = agrees::<Attend<53, 11>>(&mut library, (&scale, &head, &keys, &values));
    assert_eq!(received, network::attention_head(scale, &head, keys.entries(), values.entries()));
}

#[test]
fn in_float8_the_exponential_softmax_and_head_agree_with_their_terms_and_parts() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    for bits in 0..256 {
        let x = Small::from_bits(bits).expect("eight bits");
        assert_eq!(agrees::<Exponential<4, 4>>(&mut library, (&x,)), x.exp());
    }
    let small = |x: Double| x.convert::<4, 4>();
    let scores: Vec<Small> =
        doubles(41, 6).into_iter().map(|x| small(x * Double::from_f64(3.0))).collect();
    let weights = agrees::<Softmax<4, 4>>(&mut library, (&scores,));
    assert_eq!(weights, network::softmax(&scores));
    let rows = |seed: u64| {
        (0..3).map(|row| doubles(seed + row, 2).into_iter().map(small).collect()).collect()
    };
    let head: Vec<Small> = doubles(61, 2).into_iter().map(small).collect();
    let keys = Kept::with_entries(HeldName::new("keys"), rows(110));
    let values = Kept::with_entries(HeldName::new("values"), rows(210));
    let scale = small(Double::from_f64(2.0_f64.sqrt()));
    let received = agrees::<Attend<4, 4>>(&mut library, (&scale, &head, &keys, &values));
    assert_eq!(received, network::attention_head(scale, &head, keys.entries(), values.entries()));
}
