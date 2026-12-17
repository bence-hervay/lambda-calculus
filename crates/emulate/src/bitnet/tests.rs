//! The pass against its specification and against arithmetic done by
//! hand, on small models whose files are built here, the malformed ones
//! included.

use std::fmt;

use lambda_library::number::float::network;
use lambda_library::{Floating, Integer};

use super::operations::QUANTISATION_FLOOR;
use super::*;
use crate::float::{ForwardError, Mathematics, rotary_angle};
use crate::huggingface::Checkpoint;
use crate::huggingface::bitnet::{
    BitNetConfig, BitNetMatrix, BitNetNorm, BitNetTensors, BitNetTensorsError, EMBEDDING,
    FINAL_NORM, Ternary, matrix_name, norm_name, read_config, scale_name,
};
use crate::model::TokenId;
use crate::safetensors::{Dtype, TensorToWrite, read as read_safetensors, write_safetensors};
use crate::sampling::SplitMix64;

/// The configuration of a small `BitNet`: width 8, two heads of width 4
/// over one key-value head, hidden width 12, two layers, ten tokens, six
/// positions.
const CONFIG: &str = r#"{
  "architectures": ["BitNetForCausalLM"],
  "bos_token_id": 1,
  "eos_token_id": 2,
  "hidden_act": "relu2",
  "hidden_size": 8,
  "intermediate_size": 12,
  "max_position_embeddings": 6,
  "model_type": "bitnet",
  "rms_norm_eps": 1e-05,
  "num_attention_heads": 2,
  "num_hidden_layers": 2,
  "num_key_value_heads": 1,
  "rope_theta": 500000.0,
  "tie_word_embeddings": true,
  "vocab_size": 10,
  "quantization_config": {"quant_method": "bitnet", "linear_class": "autobitlinear", "quantization_mode": "offline"}
}"#;

fn config() -> BitNetConfig {
    read_config(CONFIG.as_bytes()).expect("a configuration the reader takes")
}

/// A tensor to write.
struct Written {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

/// The bfloat16 bytes of `values`, each a multiple of 1/64 below 4 in
/// magnitude, which bfloat16 holds exactly.
fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| {
            assert_eq!(value.to_bits() & 0xffff, 0, "{value} is a bfloat16");
            ((value.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect()
}

/// A multiple of 1/64 from `low` to `high`, drawn from `generator`.
fn draw(generator: &mut SplitMix64, low: f32, high: f32) -> f32 {
    let steps = ((high - low) * 64.0) as u64;
    low + (generator.next_u64() % (steps + 1)) as f32 / 64.0
}

/// The bytes of a matrix of `rows` by `columns` weights packed as the
/// reader documents: the four quarters of the rows in bits 0, 2, 4, 6.
fn pack(rows: usize, columns: usize, weights: &[Ternary]) -> Vec<u8> {
    let quarter = rows / 4;
    let mut packed = vec![0_u8; quarter * columns];
    for row in 0..rows {
        for column in 0..columns {
            let code = weights[row * columns + column].code();
            packed[(row % quarter) * columns + column] |= code << (2 * (row / quarter));
        }
    }
    packed
}

/// The tensors of a small `BitNet` drawn from `seed`, sorted by name.
fn tensors(seed: u64) -> Vec<Written> {
    let shape = config().shape;
    let mut generator = SplitMix64::new(seed);
    let mut float = |name: String, shape: Vec<usize>, low: f32, high: f32| {
        let count: usize = shape.iter().product();
        let values: Vec<f32> = (0..count).map(|_| draw(&mut generator, low, high)).collect();
        Written { name, dtype: Dtype::BF16, shape, bytes: bf16_bytes(&values) }
    };
    let mut written =
        vec![float(EMBEDDING.to_owned(), vec![shape.vocabulary(), shape.width()], -2.0, 2.0)];
    for layer in 0..shape.layers() {
        for norm in BitNetNorm::ALL {
            written.push(float(norm_name(norm, layer), vec![norm.width(&shape)], 0.5, 1.5));
        }
        for matrix in BitNetMatrix::ALL {
            written.push(float(scale_name(matrix, layer), vec![1], 0.25, 1.5));
        }
    }
    written.push(float(FINAL_NORM.to_owned(), vec![shape.width()], 0.5, 1.5));
    let mut generator = SplitMix64::new(seed ^ 0x5eed);
    for layer in 0..shape.layers() {
        for matrix in BitNetMatrix::ALL {
            let (rows, columns) = matrix.size(&shape);
            let weights: Vec<Ternary> = (0..rows * columns)
                .map(|_| Ternary::ALL[(generator.next_u64() % 3) as usize])
                .collect();
            written.push(Written {
                name: matrix_name(matrix, layer),
                dtype: Dtype::U8,
                shape: vec![rows / 4, columns],
                bytes: pack(rows, columns, &weights),
            });
        }
    }
    written.sort_by(|left, right| left.name.cmp(&right.name));
    written
}

fn file_of(written: &[Written]) -> Vec<u8> {
    let to_write: Vec<TensorToWrite<'_>> = written
        .iter()
        .map(|tensor| TensorToWrite {
            name: &tensor.name,
            dtype: tensor.dtype,
            shape: &tensor.shape,
            bytes: &tensor.bytes,
        })
        .collect();
    write_safetensors(&[("format", "pt")], &to_write)
}

/// The file of a small `BitNet` drawn from `seed`: width 8, two layers,
/// ten tokens, six positions.
pub(crate) fn small_model_file(seed: u64) -> Vec<u8> {
    file_of(&tensors(seed))
}

/// What `run` makes of the model whose file is `bytes`.
pub(crate) fn with_model<R>(bytes: &[u8], run: impl FnOnce(&BitNetModel<'_>) -> R) -> R {
    let config = config();
    let file = read_safetensors(bytes).expect("well formed");
    let checkpoint = Checkpoint::single(&file);
    let tensors = BitNetTensors::new(&config, &checkpoint).expect("accounted for");
    let model = BitNetModel::new(&config, &tensors).expect("finite");
    run(&model)
}

/// What [`BitNetModel::new`] makes of the tensors `written`.
fn model_error(written: &[Written]) -> BitNetTensorsError {
    let config = config();
    let bytes = file_of(written);
    let file = read_safetensors(&bytes).expect("well formed");
    let checkpoint = Checkpoint::single(&file);
    let tensors = BitNetTensors::new(&config, &checkpoint).expect("accounted for");
    BitNetModel::new(&config, &tensors).expect_err("refused")
}

fn tokens(ids: &[u32]) -> Vec<TokenId> {
    ids.iter().copied().map(TokenId::new).collect()
}

/// The scores of the cached pass in `F` after each of `ids`.
fn cached<F: Float>(model: &BitNetModel<'_>, ids: &[TokenId]) -> Vec<Vec<F>> {
    let mut forward = BitNetForward::<F>::new(model);
    ids.iter().map(|&token| forward.step(token).expect("within the model").to_vec()).collect()
}

fn same_bits<F: Float>(left: &[Vec<F>], right: &[Vec<F>]) -> bool {
    left.len() == right.len()
        && left.iter().zip(right).all(|(left, right)| {
            left.len() == right.len()
                && left.iter().zip(right).all(|(a, b)| a.to_f64().to_bits() == b.to_f64().to_bits())
        })
}

#[test]
fn the_cached_pass_gives_the_scores_of_the_specification_to_the_bit() {
    for seed in 0..4 {
        with_model(&file_of(&tensors(seed)), |model| {
            for ids in [&[1, 4, 4, 9, 0, 7][..], &[3], &[2, 2, 2, 2, 2, 2]] {
                let ids = tokens(ids);
                let double: Vec<Vec<f64>> = cached(model, &ids);
                assert!(same_bits(&double, &specification(model, &ids).expect("fits")));
                let single: Vec<Vec<f32>> = cached(model, &ids);
                assert!(same_bits(&single, &specification(model, &ids).expect("fits")));
                // The two formats are two evaluations of one model.
                let largest = double
                    .iter()
                    .flatten()
                    .zip(single.iter().flatten())
                    .map(|(&a, &b)| (a - f64::from(b)).abs())
                    .fold(0.0, f64::max);
                assert!(largest < 1.0, "{largest}");
            }
        });
    }
}

#[test]
fn a_new_sequence_after_a_reset_has_the_scores_of_the_first() {
    with_model(&file_of(&tensors(7)), |model| {
        let ids = tokens(&[5, 6, 7]);
        let mut forward = BitNetForward::<f64>::new(model);
        let first: Vec<Vec<f64>> =
            ids.iter().map(|&token| forward.step(token).expect("fits").to_vec()).collect();
        assert_eq!(forward.position().0, 3);
        forward.reset();
        assert_eq!(forward.position().0, 0);
        let second: Vec<Vec<f64>> =
            ids.iter().map(|&token| forward.step(token).expect("fits").to_vec()).collect();
        assert!(same_bits(&first, &second));
    });
}

#[test]
fn a_token_past_the_vocabulary_or_a_full_context_is_refused_and_changes_nothing() {
    with_model(&file_of(&tensors(1)), |model| {
        let mut forward = BitNetForward::<f64>::new(model);
        assert_eq!(
            forward.step(TokenId::new(10)).map(<[f64]>::to_vec),
            Err(ForwardError::TokenOutOfRange { token: TokenId::new(10), vocabulary: 10 })
        );
        assert_eq!(forward.position().0, 0);
        let ids = tokens(&[1, 2, 3, 4, 5, 6]);
        let scores: Vec<Vec<f64>> =
            ids.iter().map(|&token| forward.step(token).expect("fits").to_vec()).collect();
        assert_eq!(
            forward.step(TokenId::new(1)).map(<[f64]>::to_vec),
            Err(ForwardError::ContextFull { context: 6 })
        );
        assert_eq!(forward.position().0, 6);
        assert!(same_bits(&scores, &specification(model, &ids).expect("six positions")));
        let seven = tokens(&[1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(
            specification::<f64>(model, &seven),
            Err(ForwardError::ContextFull { context: 6 })
        );
        assert_eq!(
            specification::<f32>(model, &tokens(&[1, 10])),
            Err(ForwardError::TokenOutOfRange { token: TokenId::new(10), vocabulary: 10 })
        );
        assert_eq!(specification::<f64>(model, &[]), Ok(Vec::new()));
    });
}

#[test]
fn the_stream_is_shown_after_the_embedding_after_every_layer_and_normalised() {
    with_model(&file_of(&tensors(2)), |model| {
        let mut forward = BitNetForward::<f64>::new(model);
        let mut stages = Vec::new();
        let mut embedded = Vec::new();
        forward
            .step_observed(TokenId::new(4), |stage, stream| {
                if stage == StreamStage::Embedding {
                    embedded = stream.to_vec();
                }
                stages.push(stage);
            })
            .expect("fits");
        assert_eq!(
            stages,
            [
                StreamStage::Embedding,
                StreamStage::Layer(0),
                StreamStage::Layer(1),
                StreamStage::Final
            ]
        );
        let row = model.embedding_row(4);
        assert_eq!(embedded, row.iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
    });
}

#[test]
fn quantisation_scales_the_largest_to_127_and_rounds_ties_to_even() {
    let mut integers = [0_i8; 7];
    let scale = quantise(&[127.0_f64, 0.5, 1.5, 2.5, -0.5, -2.5, -126.4], &mut integers);
    assert_eq!(scale, 1.0);
    assert_eq!(integers, [127, 0, 2, 2, 0, -2, -126]);
    let scale = quantise(&[-2.0_f32, 1.0, 0.25, 0.0, 0.0, 0.0, 0.0], &mut integers);
    assert_eq!(scale, 63.5);
    // 63.5 is a tie, to 64; 15.875 is not.
    assert_eq!(integers, [-127, 64, 16, 0, 0, 0, 0]);
    // A vector smaller than the floor is scaled as if its largest were
    // the floor, each format's own nearest 10⁻⁵.
    let mut three = [0_i8; 3];
    assert_eq!(quantise(&[0.0_f64; 3], &mut three), 127.0 / 1e-5);
    assert_eq!(three, [0, 0, 0]);
    assert_eq!(quantise(&[4e-6_f64, -1e-6, 0.0], &mut three), 127.0 / 1e-5);
    assert_eq!(three, [51, -13, 0]);
    assert_eq!(quantise(&[0.0_f32; 3], &mut three), 127.0 / 1e-5_f32);
}

#[test]
fn a_constant_written_in_decimal_is_each_formats_nearest() {
    assert_eq!(f64::from_decimal(1e-5), 1e-5_f64);
    assert_ne!(f64::from(1e-5_f32), 1e-5_f64);
    assert_eq!(f32::from_decimal(1e-5), 1e-5_f32);
    assert_eq!(f64::from_decimal(500_000.0), 500_000.0);
}

#[test]
fn binary32_holds_every_sum_below_two_to_the_twenty_fourth() {
    assert_eq!(f32::from_integer((1 << 24) - 1), 16_777_215.0);
    assert_eq!(f32::from_integer(-(1 << 24) + 1), -16_777_215.0);
    assert_eq!(f64::from_integer(i32::MIN), -2_147_483_648.0);
}

#[test]
#[should_panic(expected = "more bits than binary32")]
fn binary32_refuses_an_integer_it_would_round() {
    let _ = f32::from_integer(1 << 24);
}

#[test]
fn a_ternary_product_is_one_integer_sum_times_the_scale_over_s() {
    let bytes = file_of(&tensors(3));
    with_model(&bytes, |model| {
        let mut generator = SplitMix64::new(11);
        for layer in model.layers() {
            for which in BitNetMatrix::ALL {
                let matrix = layer.matrix(which);
                let input: Vec<i8> = (0..matrix.columns())
                    .map(|_| (generator.next_u64() % 256) as u8 as i8)
                    .collect();
                let mut sums = vec![0; matrix.rows()];
                ternary_sums(matrix, &input, &mut sums);
                for (row, &sum) in sums.iter().enumerate() {
                    let plain: i32 = (0..matrix.columns())
                        .map(|column| {
                            i32::from(matrix.weight(row, column).value()) * i32::from(input[column])
                        })
                        .sum();
                    assert_eq!(sum, plain, "{which} row {row}");
                }
                let mut output = vec![0.0_f64; matrix.rows()];
                apply_ternary(matrix, &input, 3.0, &mut vec![0; matrix.rows()], &mut output);
                let factor = f64::from(matrix.scale().value()) / 3.0;
                for (out, &sum) in output.iter().zip(&sums) {
                    assert_eq!(*out, f64::from(sum) * factor);
                }
            }
        }
    });
}

#[test]
fn normalisation_divides_by_the_root_mean_square_plus_epsilon() {
    let mut output = [0.0_f64; 2];
    rms_norm(&[3.0, 4.0], &[1.0, 2.0], 0.5, &mut output);
    let reciprocal = 1.0 / 13.0_f64.sqrt();
    assert_eq!(output, [reciprocal * 3.0, 2.0 * (reciprocal * 4.0)]);
}

#[test]
fn the_squared_rectifier_drops_negative_gates() {
    let mut gate = [-1.0_f64, 2.0, 0.0, 0.5];
    relu_squared(&mut gate, &[5.0, 3.0, 7.0, -4.0]);
    assert_eq!(gate, [0.0, 12.0, 0.0, -1.0]);
}

#[test]
fn rotation_turns_entry_i_with_entry_i_plus_half_a_head() {
    let mut vector = [1.0_f64, 1.0, 0.0, 0.0];
    rotate(&mut vector, 4, 1, 10_000.0);
    // Pair 0, entries 0 and 2, turns by one radian; pair 1, entries 1
    // and 3, by a hundredth, all in binary64.
    let angle = 1.0 / 10_000.0_f64.powf(0.5);
    assert_eq!(angle, 0.01);
    assert_eq!(vector, [1.0_f64.cos(), angle.cos(), 1.0_f64.sin(), angle.sin()]);
    let mut unturned = [0.5_f64, -2.0];
    rotate(&mut unturned, 2, 0, 500_000.0);
    assert_eq!(unturned, [0.5, -2.0]);
    // In binary32 the angles, cosines and sines are the float pass's.
    let mut single = [0.25_f32, -1.5, 2.0, 0.75];
    rotate(&mut single, 4, 7, 500_000.0);
    let host = Mathematics::Host;
    let turned = |pair| {
        let angle = rotary_angle(host, 7, pair, 4, 500_000.0);
        (host.cos(angle), host.sin(angle))
    };
    let ((c0, s0), (c1, s1)) = (turned(0), turned(1));
    assert_eq!(
        single,
        [0.25 * c0 - 2.0 * s0, -1.5 * c1 - 0.75 * s1, 0.25 * s0 + 2.0 * c0, -1.5 * s1 + 0.75 * c1]
    );
}

#[test]
fn the_softmax_is_shifted_by_its_greatest_entry() {
    let mut entries = [1000.0_f64, 1000.0, 0.0];
    softmax(&mut entries);
    assert_eq!(entries, [0.5, 0.5, 0.0]);
    let mut none: [f64; 0] = [];
    softmax(&mut none);
    assert_eq!(dot::<f64>(&[], &[]), 0.0);
    // From the first term: in binary64 1e17 + 1 − 1e17 is 0 that way.
    assert_eq!(dot(&[1e17_f64, 1.0, -1e17], &[1.0, 1.0, 1.0]), 0.0);
}

#[test]
fn a_gain_or_an_embedding_that_is_not_finite_is_refused_where_it_stands() {
    let infinity = 0x7f80_u16.to_le_bytes();
    let not_a_number = 0x7fc0_u16.to_le_bytes();
    let gain = norm_name(BitNetNorm::FeedForwardSub, 1);
    for (name, entry, bytes) in [
        (gain.clone(), 5, infinity),
        (EMBEDDING.to_owned(), 8 * 3 + 2, not_a_number),
        (FINAL_NORM.to_owned(), 7, infinity),
    ] {
        let mut written = tensors(4);
        let tensor = written.iter_mut().find(|tensor| tensor.name == name).expect("written");
        tensor.bytes[2 * entry..2 * entry + 2].copy_from_slice(&bytes);
        match model_error(&written) {
            BitNetTensorsError::NotFinite { name: found, row, column, .. } => {
                assert_eq!(found, name);
                let place = if name == EMBEDDING { (entry / 8, entry % 8) } else { (0, entry) };
                assert_eq!((row, column), place);
            }
            other => panic!("{other:?}"),
        }
    }
}

/// The library's number of a value of the pass in binary64 or binary32.
trait LibraryNumber: Float {
    type Number: Copy + PartialEq + fmt::Debug;

    fn number(self) -> Self::Number;
}

impl LibraryNumber for f64 {
    type Number = Floating<53, 11>;

    fn number(self) -> Self::Number {
        Floating::from_f64(self)
    }
}

impl LibraryNumber for f32 {
    type Number = Floating<24, 8>;

    fn number(self) -> Self::Number {
        Floating::from_f32(self)
    }
}

/// The library's numbers of `values`.
fn numbers<F: LibraryNumber>(values: &[F]) -> Vec<F::Number> {
    values.iter().map(|&x| x.number()).collect()
}

/// `count` values from `low` to `high`, drawn from `seed`, in `F`.
fn drawn<F: Float>(seed: u64, count: usize, low: f32, high: f32) -> Vec<F> {
    let mut generator = SplitMix64::new(seed);
    (0..count).map(|_| F::from_f32(draw(&mut generator, low, high))).collect()
}

/// The pass's operations and the float family's references, in one
/// format, on the same numbers: the native definitions of the library's
/// components follow those references, so these say that the pass and
/// the components agree to the bit wherever they meet.
macro_rules! operations_are_the_float_familys {
    ($name:ident, $format:ty, $precision:literal, $exponent:literal) => {
        #[test]
        fn $name() {
            type Number = Floating<$precision, $exponent>;
            let epsilon = <$format>::from_decimal(QUANTISATION_FLOOR);
            for (seed, length) in [(1_u64, 8_usize), (2, 37), (3, 64)] {
                let input: Vec<$format> = drawn(seed, length, -3.0, 3.0);
                let gains: Vec<f32> = drawn::<f32>(seed + 10, length, 0.5, 1.5);
                let mut normalised = vec![0.0; length];
                rms_norm(&input, &gains, epsilon, &mut normalised);
                let wide_gains: Vec<$format> =
                    gains.iter().map(|&g| <$format>::from_f32(g)).collect();
                let reference = network::rms_norm::<$precision, $exponent>(
                    epsilon.number(),
                    &numbers(&wide_gains),
                    &numbers(&input),
                );
                assert_eq!(numbers(&normalised), reference, "normalisation of {length}");

                let mut quantised = vec![0_i8; length];
                let scale = quantise(&input, &mut quantised);
                let (reference_scale, integers) = network::quantize::<$precision, $exponent>(
                    8,
                    <$format>::from_decimal(QUANTISATION_FLOOR).number(),
                    &numbers(&input),
                );
                assert_eq!(scale.number(), reference_scale, "the scale of {length}");
                let quantised: Vec<Integer> =
                    quantised.iter().map(|&k| Integer::from(i64::from(k))).collect();
                assert_eq!(quantised, integers, "the integers of {length}");

                let up: Vec<$format> = drawn(seed + 20, length, -2.0, 2.0);
                let mut gate = input.clone();
                relu_squared(&mut gate, &up);
                let reference = network::squared_gated_unit(&numbers(&input), &numbers(&up));
                assert_eq!(numbers(&gate), reference, "squared gated unit of {length}");

                let head_width = 8;
                let whole = length - length % head_width;
                let mut turned = input[..whole].to_vec();
                rotate(&mut turned, head_width, 5, 500_000.0);
                let half = head_width / 2;
                for (head, original) in input[..whole].chunks_exact(head_width).enumerate() {
                    for pair in 0..half {
                        let (cosine, sine) = rotary_turn::<$format>(5, pair, head_width, 500_000.0);
                        let (a, b) = network::turn(
                            (cosine.number(), sine.number()),
                            original[pair].number(),
                            original[pair + half].number(),
                        );
                        let start = head * head_width;
                        assert_eq!(turned[start + pair].number(), a, "turned pair {pair}");
                        assert_eq!(turned[start + pair + half].number(), b, "turned pair {pair}");
                    }
                }
            }
            // The edges: zeros, infinities and the NaN, through the gated
            // unit and the quantisation.
            let edges: [$format; 6] = [0.0, -0.0, 2.5, -2.5, <$format>::INFINITY, <$format>::NAN];
            for &g in &edges {
                for &u in &edges {
                    let mut gate = [g];
                    relu_squared(&mut gate, &[u]);
                    let reference: Number =
                        network::squared_gated_unit(&[g.number()], &[u.number()])[0];
                    assert!(
                        gate[0].number() == reference || (gate[0].is_nan() && reference.is_nan()),
                        "the squared gated unit of {g} and {u}"
                    );
                }
            }
            for edge in [[1.0, <$format>::NAN], [<$format>::INFINITY, 1.0], [0.0, -0.0]] {
                let mut quantised = [0_i8; 2];
                let scale = quantise(&edge, &mut quantised);
                let (reference, integers) = network::quantize::<$precision, $exponent>(
                    8,
                    <$format>::from_decimal(QUANTISATION_FLOOR).number(),
                    &numbers(&edge),
                );
                assert!(
                    scale.number() == reference || (scale.is_nan() && reference.is_nan()),
                    "the scale of {edge:?}"
                );
                let quantised: Vec<Integer> =
                    quantised.iter().map(|&k| Integer::from(i64::from(k))).collect();
                assert_eq!(quantised, integers, "the integers of {edge:?}");
            }
        }
    };
}

operations_are_the_float_familys!(binary64_operations_are_the_float_familys, f64, 53, 11);
operations_are_the_float_familys!(binary32_operations_are_the_float_familys, f32, 24, 8);

#[test]
fn binary32_softmax_and_attention_are_the_float_familys() {
    let scores: Vec<f32> = drawn(7, 23, -9.0, 9.0);
    let mut weights = scores.clone();
    softmax(&mut weights);
    assert_eq!(numbers(&weights), network::softmax(&numbers(&scores)));
    // A head reading five positions as the pass does: the scores over the
    // root of the width, their softmax, and the values added up position
    // by position.
    let width = 4;
    let query: Vec<f32> = drawn(8, width, -2.0, 2.0);
    let keys: Vec<Vec<f32>> = (0..5).map(|seed| drawn(20 + seed, width, -2.0, 2.0)).collect();
    let values: Vec<Vec<f32>> = (0..5).map(|seed| drawn(40 + seed, width, -2.0, 2.0)).collect();
    let scale = f32::from_integer(4).sqrt();
    let mut weights: Vec<f32> = keys.iter().map(|key| dot(&query, key) / scale).collect();
    softmax(&mut weights);
    let received: Vec<f32> = (0..width)
        .map(|column| {
            weights
                .iter()
                .zip(&values)
                .fold(0.0, |sum, (&weight, value)| sum + weight * value[column])
        })
        .collect();
    let keys: Vec<Vec<_>> = keys.iter().map(|key| numbers(key)).collect();
    let values: Vec<Vec<_>> = values.iter().map(|value| numbers(value)).collect();
    let reference = network::attention_head(scale.number(), &numbers(&query), &keys, &values);
    assert_eq!(numbers(&received), reference);
}

/// The library's linear map and feed-forward part, natively, against the
/// pass's operations on a made-up model, in one format: every matrix of a
/// layer applied to one stream, and the feed-forward part added to it,
/// equal to the bit.
macro_rules! parts_are_the_passs {
    ($name:ident, $F:ty, $P:literal, $W:literal) => {
        #[test]
        fn $name() {
            use lambda_library::components::model::bitnet::components::{FeedForward, Linear};
            use lambda_library::evaluation::native;
            use lambda_library::{Held, HeldName, Lifetime};

            let bytes = file_of(&tensors(17));
            with_model(&bytes, |model| {
                let shape = model.shape();
                let (width, hidden) = (shape.width(), shape.hidden());
                let epsilon = <$F>::from_decimal(model.constants().norm_epsilon);
                let floor = <$F>::from_decimal(QUANTISATION_FLOOR);
                let stream: Vec<$F> = drawn(23, width, -2.0, 2.0);
                let mut sums = vec![0; width.max(hidden)];
                for (number, layer) in model.layers().iter().enumerate() {
                    // Every matrix of the layer on the stream, quantised once.
                    let mut quantised = vec![0; width];
                    let scale = quantise(&stream, &mut quantised);
                    for which in BitNetMatrix::ALL {
                        let matrix = layer.matrix(which);
                        if matrix.columns() != width {
                            continue;
                        }
                        let mut applied = vec![<$F>::ZERO; matrix.rows()];
                        apply_ternary(
                            matrix,
                            &quantised,
                            scale,
                            &mut sums[..matrix.rows()],
                            &mut applied,
                        );
                        let held = Held::new(
                            HeldName::new(format!("layer {number} {which:?}")),
                            library::ternary_matrix::<$P, $W>(matrix),
                        );
                        let library = native::<Linear<$P, $W>>((
                            &(),
                            &numbers(&[floor])[0],
                            &held,
                            &numbers(&stream),
                        ));
                        assert_eq!(library, numbers(&applied), "layer {number} {which:?}");
                    }
                    // The feed-forward part, in the pass's order.
                    let mut normalised = vec![<$F>::ZERO; width];
                    rms_norm(
                        &stream,
                        layer.gains(BitNetNorm::PostAttention),
                        epsilon,
                        &mut normalised,
                    );
                    let scale = quantise(&normalised, &mut quantised);
                    let (mut gate, mut up) = (vec![<$F>::ZERO; hidden], vec![<$F>::ZERO; hidden]);
                    let gate_matrix = layer.matrix(BitNetMatrix::Gate);
                    apply_ternary(gate_matrix, &quantised, scale, &mut sums[..hidden], &mut gate);
                    let up_matrix = layer.matrix(BitNetMatrix::Up);
                    apply_ternary(up_matrix, &quantised, scale, &mut sums[..hidden], &mut up);
                    relu_squared(&mut gate, &up);
                    let mut hidden_normalised = vec![<$F>::ZERO; hidden];
                    let gains = layer.gains(BitNetNorm::FeedForwardSub);
                    rms_norm(&gate, gains, epsilon, &mut hidden_normalised);
                    let mut hidden_quantised = vec![0; hidden];
                    let scale = quantise(&hidden_normalised, &mut hidden_quantised);
                    let mut added = vec![<$F>::ZERO; width];
                    let down = layer.matrix(BitNetMatrix::Down);
                    apply_ternary(down, &hidden_quantised, scale, &mut sums[..width], &mut added);
                    let mut expected = stream.clone();
                    add(&mut expected, &added);
                    let parts = Held::new(
                        HeldName::new(format!("layer {number} feed-forward part")),
                        library::feed_forward_weights::<$P, $W>(
                            layer,
                            number,
                            Lifetime::Application,
                        ),
                    );
                    let library = native::<FeedForward<$P, $W>>((
                        &(),
                        &numbers(&[epsilon])[0],
                        &numbers(&[floor])[0],
                        &parts,
                        &numbers(&stream),
                    ));
                    assert_eq!(library, numbers(&expected), "layer {number}");
                }
            });
        }
    };
}

parts_are_the_passs!(binary64_linear_maps_and_feed_forward_parts_are_the_passs, f64, 53, 11);
parts_are_the_passs!(binary32_linear_maps_and_feed_forward_parts_are_the_passs, f32, 24, 8);

/// The library's step on a made-up model, natively, against the pass in
/// one format: at every position the final normalised stream to the bit,
/// and the classifier's token the first greatest of the pass's scores.
fn the_step_is_the_pass<F: LibraryNumber<Number = Floating<P, W>>, const P: usize, const W: usize>(
    model: &BitNetModel<'_>,
    ids: &[TokenId],
) where
    Floating<P, W>: lambda_library::number::FixedExponential,
{
    use lambda_library::components::model::bitnet::BitNetForward as Step;
    let weights = library::model_weights::<F, P, W>(model, library::HoldOptions::DEFAULT)
        .expect("the library takes the model");
    let mut step = Step::new(&weights);
    let mut pass = BitNetForward::<F>::new(model);
    for &token in ids {
        let mut last = Vec::new();
        let scores = pass
            .step_observed(token, |stage, stream| {
                if stage == StreamStage::Final {
                    last = stream.to_vec();
                }
            })
            .expect("within the model")
            .to_vec();
        let stepped = step.step(token).expect("within the model");
        let bits =
            |numbers: &[Floating<P, W>]| numbers.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&stepped.stream), bits(&numbers(&last)));
        let greatest = (0..scores.len())
            .fold(0, |best, index| if scores[index] > scores[best] { index } else { best });
        assert_eq!(stepped.token.index(), greatest);
    }
}

#[test]
fn the_librarys_step_is_the_pass_to_the_bit_in_either_format() {
    for seed in 0..3 {
        with_model(&file_of(&tensors(seed)), |model| {
            for ids in [&[1, 4, 4, 9, 0, 7][..], &[3], &[2, 2, 2]] {
                the_step_is_the_pass::<f64, 53, 11>(model, &tokens(ids));
                the_step_is_the_pass::<f32, 24, 8>(model, &tokens(ids));
            }
        });
    }
}

/// The library's step on a made-up model through the staged evaluator,
/// every application reduced and compared but the products, the
/// classifier and its first pass, which are descended into: what it
/// computes natively, at the first position and those after.
#[test]
fn the_librarys_step_reduced_by_its_parts_is_its_native_step() {
    use lambda_library::StandardLibrary;
    use lambda_library::components::model::bitnet::BitNetForward as Step;
    use lambda_library::evaluation::{ComponentIdentity, Stage, Staged};
    use lambda_reduce::Fuel;

    let descended =
        ["model_bitnet_ternary_apply", "model_bitnet_classify", "integer_matrix_apply_formed"];
    let policy = |component: &ComponentIdentity| {
        if descended.contains(&component.name) { Stage::Descend } else { Stage::Compare }
    };
    with_model(&file_of(&tensors(5)), |model| {
        let weights = library::model_weights::<f64, 53, 11>(model, library::HoldOptions::DEFAULT)
            .expect("the library takes the model");
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let mut staged = Staged::new(&mut library, policy, Fuel::UNLIMITED);
        let (mut native, mut reduced) = (Step::new(&weights), Step::new(&weights));
        for token in tokens(&[1, 7]) {
            let expected = native.step(token).expect("within the model");
            assert_eq!(reduced.step_with(&mut staged, token), Ok(expected));
        }
    });
}

/// The library's step on a made-up model run in one session, every
/// application reduced but the products and the classifier, which are
/// descended into: the run written as its chain reduces on the plain
/// machine to the run's results, and the stream the first layer leaves
/// among them, with the key and the value it kept, is what the layer's
/// whole term gives.
#[test]
fn the_steps_run_as_its_chain_reduces_to_what_the_layers_whole_term_gives() {
    use lambda_library::StandardLibrary;
    use lambda_library::components::model::bitnet::BitNetForward as Step;
    use lambda_library::components::model::bitnet::components::{Embed, Layer, Lookup};
    use lambda_library::encoding::Encoding;
    use lambda_library::evaluation::{
        ComponentIdentity, Evaluator, Held, HeldName, Stage, Staged, native,
    };
    use lambda_library::typed::{Float as Number, List};
    use lambda_reduce::{
        CompactionPolicy, Fuel, MachineOptions, Normalizer, ReadBackLimit, SessionOptions,
    };
    use lambda_syntax::graph::ByteLimit;
    use lambda_term::{NodeLimit, TermStore};

    use crate::run::journal::{EntryIndex, Journal, Sources, Unpacker};

    with_model(&file_of(&tensors(2)), |model| {
        let weights = library::model_weights::<f32, 24, 8>(model, library::HoldOptions::DEFAULT)
            .expect("the library takes the model");
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let policy = |component: &ComponentIdentity| match component.name {
            "model_bitnet_ternary_apply"
            | "model_bitnet_classify"
            | "integer_matrix_apply_formed" => Stage::Descend,
            _ => Stage::Reduce,
        };
        let session = SessionOptions {
            machine: MachineOptions::DEFAULT,
            compaction: CompactionPolicy::DEFAULT,
        };
        let journal = Journal::new(ByteLimit::DEFAULT);
        let mut staged = Staged::with_observer(&mut library, policy, journal, Fuel::UNLIMITED)
            .in_session(session);
        let mut step = Step::new(&weights);
        let token = TokenId::new(4);
        step.step_with(&mut staged, token).expect("a step");
        let journal = staged.into_observer();
        assert_eq!(journal.failure(), None);

        let held = library::held_table(&weights);
        let sources = Sources { journal: &journal, library: &library, held: &held };
        let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
        let mut chain = unpacker.chain(sources, NodeLimit::UNLIMITED).expect("built");
        let mut normalizer = Normalizer::new(MachineOptions::DEFAULT);
        let reduction = normalizer
            .normalize(&mut chain.store, chain.term, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED)
            .expect("reduces");
        let results = unpacker.chain_result(sources, &mut chain.store).expect("made");
        assert_eq!(reduction.outcome.finished(), Some(results));

        // The first layer's stream: the second residual of the run, its
        // feed-forward part's.
        let residual = (0..journal.len())
            .map(EntryIndex::new)
            .filter(|&entry| {
                let entry = journal.entry(entry);
                entry.parent.is_none()
                    && journal.component(entry.component).name == "float_vector_add"
            })
            .nth(1)
            .expect("two residuals a layer");
        assert!(chain.applications.contains(&residual), "the residual is bound in the chain");
        let mut store = TermStore::new();
        let value = journal.entry(residual).result.expect("a result");
        let term = journal.value(value).term(&mut store).expect("a kept residual");
        let after = List::<Number<24, 8>>::decode(&store, term).expect("a stream");

        let row = native::<Lookup>((&weights.classifier().embedding, &(token.index() as u64)));
        let x = native::<Embed<24, 8>>((&(), &row));
        let constants = Held::new(HeldName::new("constants"), *weights.constants());
        let parts = Held::new(HeldName::new("layer 0"), weights.layers()[0].clone());
        let empty = vec![Vec::new(); weights.shape().key_value_heads()];
        let whole = |_: &ComponentIdentity| Stage::Compare;
        let mut compared = Staged::new(&mut library, whole, Fuel::UNLIMITED);
        let (stream, (keys, values)) = compared
            .apply::<Layer<24, 8>>((
                &(),
                &constants,
                &parts,
                weights.rotary_row(0),
                &empty,
                &empty,
                &x,
            ))
            .expect("the layer's term reduces to its native definition");
        assert_eq!(stream, after);
        for (head, (key, value)) in keys.iter().zip(&values).enumerate() {
            let cache = step.cache(0, head);
            assert_eq!((key, value), (&cache.keys.entries()[0], &cache.values.entries()[0]));
        }
    });
}

#[test]
fn a_model_measured_a_row_at_a_time_is_as_long_as_its_term_built_whole() {
    with_model(&small_model_file(5), |model| {
        let options = library::HoldOptions::DEFAULT;
        let weights = library::model_weights::<f64, 53, 11>(model, options).expect("held");
        let bits = super::size::model_bits(&weights, options.form);
        assert_eq!(bits, super::size::model_bits_whole(&weights));
        assert!(bits.matrices > 0 && bits.embedding > 0 && bits.classifier > 0);
        assert_eq!(
            bits.total(),
            bits.matrices + bits.gains + bits.rotary + bits.classifier + bits.embedding
        );
    });
}
