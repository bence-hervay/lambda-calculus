//! The `BitNet` reader on small files built here, the malformed ones
//! included.

use super::*;
use crate::huggingface::{Checkpoint, ConfigError, FieldError, FieldErrorKind, read_index};
use crate::json::{JsonErrorKind, Kind, LengthLimit, ParseOptions};
use crate::model::{Constants, ShapeError, Sizes, TokenId};
use crate::safetensors::{
    Dtype, FloatFormat, TensorToWrite, read as read_safetensors, write_safetensors,
};

const SIZES: Sizes = Sizes {
    width: 8,
    hidden: 12,
    layers: 2,
    heads: 2,
    key_value_heads: 1,
    vocabulary: 10,
    context: 16,
};

/// The members of a configuration of a `BitNet` of [`SIZES`], in the order
/// and with the fields of the released file's.
const MEMBERS: [(&str, &str); 20] = [
    ("architectures", r#"["BitNetForCausalLM"]"#),
    (
        "auto_map",
        r#"{"AutoConfig": "configuration_bitnet.BitNetConfig", "AutoModelForCausalLM": "modeling_bitnet.BitNetForCausalLM"}"#,
    ),
    ("bos_token_id", "1"),
    ("eos_token_id", "2"),
    ("hidden_act", r#""relu2""#),
    ("hidden_size", "8"),
    ("initializer_range", "0.02"),
    ("intermediate_size", "12"),
    ("max_position_embeddings", "16"),
    ("model_type", r#""bitnet""#),
    ("rms_norm_eps", "1e-05"),
    ("num_attention_heads", "2"),
    ("num_hidden_layers", "2"),
    ("num_key_value_heads", "1"),
    ("rope_theta", "500000.0"),
    ("tie_word_embeddings", "true"),
    ("torch_dtype", r#""bfloat16""#),
    ("use_cache", "true"),
    ("vocab_size", "10"),
    (
        "quantization_config",
        r#"{"quant_method": "bitnet", "linear_class": "autobitlinear", "quantization_mode": "offline"}"#,
    ),
];

/// The configuration's text, each member of `changes` replacing the one of
/// its name (or added at the end), or removing it if `None`.
fn config_text(changes: &[(&str, Option<&str>)]) -> String {
    let mut members: Vec<(String, String)> =
        MEMBERS.iter().map(|&(key, value)| (key.to_owned(), value.to_owned())).collect();
    for &(key, value) in changes {
        let position = members.iter().position(|(name, _)| name == key);
        match (position, value) {
            (Some(position), Some(value)) => members[position].1 = value.to_owned(),
            (Some(position), None) => {
                members.remove(position);
            }
            (None, Some(value)) => members.push((key.to_owned(), value.to_owned())),
            (None, None) => panic!("no member {key}"),
        }
    }
    let members: Vec<String> =
        members.iter().map(|(key, value)| format!("  \"{key}\": {value}")).collect();
    format!("{{\n{}\n}}", members.join(",\n"))
}

fn config() -> BitNetConfig {
    read_config(config_text(&[]).as_bytes()).expect("a config the reader takes")
}

/// The field error `text` gives.
fn field_error(text: &str) -> FieldError {
    match read_config(text.as_bytes()) {
        Err(ConfigError::Field(error)) => error,
        other => panic!("{other:?} for {text}"),
    }
}

#[test]
fn a_configuration_reads_into_its_shape_constants_and_tokens() {
    let config = config();
    assert_eq!(*config.shape.sizes(), SIZES);
    assert_eq!(config.constants, Constants { norm_epsilon: 1e-5, rotary_base: 500_000.0 });
    assert_eq!(config.beginning, Some(TokenId::new(1)));
    assert_eq!(config.ends, [TokenId::new(2)]);
    // Without `num_key_value_heads`, every head has its own keys.
    let config =
        read_config(config_text(&[("num_key_value_heads", None)]).as_bytes()).expect("taken");
    assert_eq!(config.shape.key_value_heads(), 2);
    // `auto_map` is accepted, or its absence; never loaded either way.
    assert!(read_config(config_text(&[("auto_map", None)]).as_bytes()).is_ok());
    assert!(read_config(config_text(&[("head_dim", Some("4"))]).as_bytes()).is_ok());
}

#[test]
fn every_field_that_must_be_there_is_asked_for() {
    for key in [
        "architectures",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "vocab_size",
        "max_position_embeddings",
        "rms_norm_eps",
        "rope_theta",
        "tie_word_embeddings",
        "quantization_config",
    ] {
        let error = field_error(&config_text(&[(key, None)]));
        assert_eq!((error.field.as_str(), &error.kind), (key, &FieldErrorKind::Missing), "{key}");
    }
    for key in ["quant_method", "linear_class", "quantization_mode"] {
        let without: Vec<String> = [
            ("quant_method", "bitnet"),
            ("linear_class", "autobitlinear"),
            ("quantization_mode", "offline"),
        ]
        .iter()
        .filter(|(name, _)| *name != key)
        .map(|(name, value)| format!("\"{name}\": \"{value}\""))
        .collect();
        let quantization = format!("{{{}}}", without.join(", "));
        let error = field_error(&config_text(&[("quantization_config", Some(&quantization))]));
        assert_eq!(error.field, format!("quantization_config.{key}"));
        assert_eq!(error.kind, FieldErrorKind::Missing);
    }
}

#[test]
fn what_a_bitnet_of_packed_weights_is_not_is_refused_where_it_stands() {
    for (key, value, field) in [
        ("architectures", r#"["LlamaForCausalLM"]"#, "architectures"),
        ("hidden_act", r#""silu""#, "hidden_act"),
        ("model_type", r#""llama""#, "model_type"),
        ("tie_word_embeddings", "false", "tie_word_embeddings"),
        ("attention_bias", "true", "attention_bias"),
        ("rope_scaling", r#"{"type": "linear", "factor": 2.0}"#, "rope_scaling"),
        ("head_dim", "3", "head_dim"),
        (
            "quantization_config",
            r#"{"quant_method": "bitnet", "linear_class": "autobitlinear", "quantization_mode": "online"}"#,
            "quantization_config.quantization_mode",
        ),
        (
            "quantization_config",
            r#"{"quant_method": "gptq", "linear_class": "autobitlinear", "quantization_mode": "offline"}"#,
            "quantization_config.quant_method",
        ),
        (
            "quantization_config",
            r#"{"quant_method": "bitnet", "linear_class": "bitlinear", "quantization_mode": "offline"}"#,
            "quantization_config.linear_class",
        ),
    ] {
        let text = config_text(&[(key, Some(value))]);
        let error = field_error(&text);
        assert_eq!(error.field, field, "{key} = {value}");
        assert!(matches!(error.kind, FieldErrorKind::Unsupported { .. }), "{error:?}");
        // The offset points at the value refused: within
        // `quantization_config`, at the string of its field.
        let first = if field.contains('.') { b'"' } else { value.as_bytes()[0] };
        assert_eq!(text.as_bytes()[error.offset as usize], first, "{field}");
    }
    for (key, value, field, kind) in [
        ("sliding_window", "4096", "sliding_window", FieldErrorKind::Unknown),
        (
            "quantization_config",
            r#"{"quant_method": "bitnet", "linear_class": "autobitlinear", "quantization_mode": "offline", "bits": 2}"#,
            "quantization_config.bits",
            FieldErrorKind::Unknown,
        ),
        (
            "auto_map",
            r#"{"AutoConfig": 1}"#,
            "auto_map.AutoConfig",
            FieldErrorKind::WrongKind { expected: Kind::String, found: Kind::Number },
        ),
        (
            "auto_map",
            r#"["configuration_bitnet.BitNetConfig"]"#,
            "auto_map",
            FieldErrorKind::WrongKind { expected: Kind::Object, found: Kind::Array },
        ),
        (
            "quantization_config",
            r#""bitnet""#,
            "quantization_config",
            FieldErrorKind::WrongKind { expected: Kind::Object, found: Kind::String },
        ),
        (
            "bos_token_id",
            "10",
            "bos_token_id",
            FieldErrorKind::OutOfRange { wanted: "a token of the vocabulary" },
        ),
    ] {
        let error = field_error(&config_text(&[(key, Some(value))]));
        assert_eq!((error.field.as_str(), &error.kind), (field, &kind), "{key} = {value}");
    }
}

#[test]
fn a_matrix_whose_rows_do_not_pack_four_to_a_byte_is_refused() {
    // Width 12 over 2 heads: heads 6 wide, and one key-value head 6 wide.
    for (changes, field) in [
        (vec![("hidden_size", Some("12"))], "num_key_value_heads"),
        (vec![("intermediate_size", Some("10"))], "intermediate_size"),
        (vec![("hidden_size", Some("10")), ("num_attention_heads", Some("5"))], "hidden_size"),
    ] {
        let error = field_error(&config_text(&changes));
        assert_eq!(error.field, field, "{changes:?}");
        assert!(matches!(error.kind, FieldErrorKind::Unsupported { .. }), "{error:?}");
    }
    assert!(matches!(
        read_config(config_text(&[("num_attention_heads", Some("3"))]).as_bytes()),
        Err(ConfigError::Shape(ShapeError::HeadsDoNotDivideWidth { width: 8, heads: 3 }))
    ));
}

#[test]
fn a_configuration_past_the_limits_of_json_is_refused() {
    let text = config_text(&[]);
    assert!(matches!(read_config(b"{\"architectures\": "), Err(ConfigError::Json(_))));
    let short = ParseOptions {
        length: LengthLimit::bytes(text.len() as u64 - 1),
        ..ParseOptions::default()
    };
    match read_config_with(text.as_bytes(), short) {
        Err(ConfigError::Json(error)) => {
            assert!(matches!(error.kind, JsonErrorKind::TooLong { .. }), "{error:?}");
        }
        other => panic!("{other:?}"),
    }
    let enough = ParseOptions { length: LengthLimit::bytes(text.len() as u64), ..short };
    assert!(read_config_with(text.as_bytes(), enough).is_ok());
}

/// A tensor to write: its name, type, shape and bytes.
#[derive(Clone)]
struct Written {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    bytes: Vec<u8>,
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

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| {
            assert_eq!(value.to_bits() & 0xffff, 0, "{value} is a bf16");
            ((value.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect()
}

/// Weight `index` of the matrix of number `seed`: every value, in no
/// simple pattern.
fn ternary(seed: usize, index: usize) -> Ternary {
    let mixed = (index.wrapping_mul(2_654_435_761) ^ seed.wrapping_mul(40_503)) >> 7;
    Ternary::ALL[mixed % 3]
}

/// The bytes of a matrix of `rows` by `columns` weights, packed as the
/// reader documents: the four quarters of the rows in bits 0, 2, 4 and 6.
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

/// The scale written for matrix `matrix` of layer `layer`: a bf16.
fn scale_value(layer: usize, matrix: usize) -> f32 {
    0.5 + layer as f32 + matrix as f32 / 8.0
}

/// An entry of the embedding or of a gain: a multiple of 1/64.
fn element(index: usize, entry: usize) -> f32 {
    ((index * 37 + entry * 11) % 257) as f32 / 64.0 - 2.0
}

/// The weights of matrix `matrix` of layer `layer`.
fn weights(layer: usize, matrix: BitNetMatrix) -> Vec<Ternary> {
    let (rows, columns) = matrix.size(&config().shape);
    let seed = layer * 7 + BitNetMatrix::ALL.iter().position(|&m| m == matrix).expect("every");
    (0..rows * columns).map(|index| ternary(seed, index)).collect()
}

/// The tensors of a checkpoint of a `BitNet` of [`SIZES`], sorted by name.
fn checkpoint_tensors() -> Vec<Written> {
    let shape = config().shape;
    let float = |name: String, shape: Vec<usize>, index: usize| {
        let count: usize = shape.iter().product();
        let values: Vec<f32> = (0..count).map(|entry| element(index, entry)).collect();
        Written { name, dtype: Dtype::BF16, shape, bytes: bf16_bytes(&values) }
    };
    let mut written = vec![float(EMBEDDING.to_owned(), vec![SIZES.vocabulary, SIZES.width], 0)];
    for layer in 0..SIZES.layers {
        for (number, norm) in BitNetNorm::ALL.into_iter().enumerate() {
            written.push(float(norm_name(norm, layer), vec![norm.width(&shape)], 1 + number));
        }
        for (number, matrix) in BitNetMatrix::ALL.into_iter().enumerate() {
            let (rows, columns) = matrix.size(&shape);
            written.push(Written {
                name: matrix_name(matrix, layer),
                dtype: Dtype::U8,
                shape: vec![rows / 4, columns],
                bytes: pack(rows, columns, &weights(layer, matrix)),
            });
            written.push(Written {
                name: scale_name(matrix, layer),
                dtype: Dtype::BF16,
                shape: vec![1],
                bytes: bf16_bytes(&[scale_value(layer, number)]),
            });
        }
    }
    written.push(float(FINAL_NORM.to_owned(), vec![SIZES.width], 9));
    written.sort_by(|left, right| left.name.cmp(&right.name));
    written
}

/// What the reader makes of `written`, read as one file.
fn read(written: &[Written]) -> Result<(), BitNetTensorsError> {
    let bytes = file_of(written);
    let file = read_safetensors(&bytes).expect("well formed");
    BitNetTensors::new(&config(), &Checkpoint::single(&file)).map(|_| ())
}

/// `written` with the tensor `name` changed by `change`.
fn changed(name: &str, change: impl FnOnce(&mut Written)) -> Vec<Written> {
    let mut written = checkpoint_tensors();
    change(written.iter_mut().find(|tensor| tensor.name == name).expect("written"));
    written
}

#[test]
fn every_weight_reads_as_it_was_packed_with_its_scale_in_its_own_bits() {
    let config = config();
    let written = checkpoint_tensors();
    let bytes = file_of(&written);
    let file = read_safetensors(&bytes).expect("well formed");
    let tensors = BitNetTensors::new(&config, &Checkpoint::single(&file)).expect("accounted for");
    assert_eq!(tensors.shape(), &config.shape);
    assert_eq!(tensors.layers().len(), SIZES.layers);
    for (layer, weights_of) in tensors.layers().iter().enumerate() {
        for (number, matrix) in BitNetMatrix::ALL.into_iter().enumerate() {
            let read = weights_of.matrix(matrix);
            let expected = weights(layer, matrix);
            let (rows, columns) = matrix.size(&config.shape);
            assert_eq!((read.rows(), read.columns()), (rows, columns));
            let mut row = vec![Ternary::Zero; columns];
            for index in 0..rows {
                read.read_row(index, &mut row);
                assert_eq!(
                    row,
                    expected[index * columns..(index + 1) * columns],
                    "{matrix} row {index}"
                );
                for (column, &weight) in row.iter().enumerate() {
                    assert_eq!(read.weight(index, column), weight);
                }
            }
            let count = |value| expected.iter().filter(|&&weight| weight == value).count() as u64;
            let counts = read.counts();
            assert_eq!(
                (counts.negative, counts.zero, counts.positive),
                (count(Ternary::Negative), count(Ternary::Zero), count(Ternary::Positive))
            );
            assert_eq!(counts.total(), (rows * columns) as u64);
            assert!(counts.negative > 0 && counts.zero > 0 && counts.positive > 0);
            let scale = read.scale();
            assert_eq!(scale.format(), FloatFormat::BF16);
            assert_eq!(scale.bits(), scale_value(layer, number).to_bits() >> 16);
            assert_eq!(scale.value(), scale_value(layer, number));
            assert_eq!(read.packed(), file.get(&matrix_name(matrix, layer)).expect("in").bytes());
        }
        for (number, norm) in BitNetNorm::ALL.into_iter().enumerate() {
            let gain = weights_of.norm(norm);
            assert_eq!((gain.rows(), gain.columns()), (1, norm.width(&config.shape)));
            let mut values = vec![0.0; gain.columns()];
            gain.read_row(0, &mut values).expect("finite");
            let expected: Vec<f32> =
                (0..values.len()).map(|entry| element(1 + number, entry)).collect();
            assert_eq!(values, expected);
            assert_eq!(gain.file(), "model.safetensors");
        }
    }
    let embedding = tensors.embedding();
    assert_eq!((embedding.rows(), embedding.columns()), (SIZES.vocabulary, SIZES.width));
    assert_eq!(embedding.format(), FloatFormat::BF16);
    let mut row = vec![0.0; SIZES.width];
    embedding.read_row(3, &mut row).expect("finite");
    let expected: Vec<f32> =
        (0..SIZES.width).map(|entry| element(0, 3 * SIZES.width + entry)).collect();
    assert_eq!(row, expected);
    tensors.final_norm().read_row(0, &mut row).expect("finite");
    assert_eq!(row, (0..SIZES.width).map(|entry| element(9, entry)).collect::<Vec<_>>());
}

#[test]
fn a_scale_of_another_float_type_keeps_its_type_and_bits() {
    let name = scale_name(BitNetMatrix::Down, 1);
    let written = changed(&name, |tensor| {
        tensor.dtype = Dtype::F32;
        tensor.bytes = 0.1_f32.to_le_bytes().to_vec();
    });
    let bytes = file_of(&written);
    let file = read_safetensors(&bytes).expect("well formed");
    let tensors = BitNetTensors::new(&config(), &Checkpoint::single(&file)).expect("accounted for");
    let scale = tensors.layers()[1].matrix(BitNetMatrix::Down).scale();
    assert_eq!(
        (scale.format(), scale.bits(), scale.value()),
        (FloatFormat::F32, 0.1_f32.to_bits(), 0.1)
    );
    let half = TernaryScale::new(FloatFormat::F16, &0x3c00_u16.to_le_bytes());
    assert_eq!((half.bits(), half.value()), (0x3c00, 1.0));
    // A scale of zero is a matrix of zeros, and taken.
    let zero = changed(&name, |tensor| tensor.bytes = vec![0, 0]);
    assert_eq!(read(&zero), Ok(()));
}

#[test]
fn the_layout_is_the_documented_one_byte_by_byte() {
    let scale = TernaryScale::new(FloatFormat::BF16, &[0x80, 0x3f]);
    // One column of four rows: the byte holds rows 0 to 3 from its low bits.
    let byte = [0b10_01_00_10];
    let matrix = TernaryMatrix::new(4, 1, &byte, scale).expect("no code 3");
    let column: Vec<i8> = (0..4).map(|row| matrix.weight(row, 0).value()).collect();
    assert_eq!(column, [1, -1, 0, 1]);
    // Eight rows of two columns: packed row r holds rows r, 2 + r, 4 + r
    // and 6 + r, from its low bits.
    let bytes = [0b00_01_10_00, 0b01_01_01_01, 0b10_10_10_10, 0b00_00_00_01];
    let matrix = TernaryMatrix::new(8, 2, &bytes, scale).expect("no code 3");
    let rows: Vec<[i8; 2]> =
        (0..8).map(|row| [0, 1].map(|column| matrix.weight(row, column).value())).collect();
    assert_eq!(rows, [[-1, 0], [1, 0], [1, 0], [1, -1], [0, 0], [1, -1], [-1, 0], [1, -1]]);
    let mut row = [Ternary::Zero; 2];
    matrix.read_row(3, &mut row);
    assert_eq!(row, [Ternary::Positive, Ternary::Negative]);
    assert_eq!(matrix.counts(), TernaryCounts { negative: 5, zero: 6, positive: 5 });
}

#[test]
fn ternary_weights_are_the_three_values_and_their_codes() {
    assert_eq!(Ternary::ALL.map(Ternary::value), [-1, 0, 1]);
    assert_eq!(Ternary::ALL.map(Ternary::code), [0, 1, 2]);
    for weight in Ternary::ALL {
        assert_eq!(Ternary::from_code(weight.code()), Some(weight));
    }
    assert_eq!(Ternary::from_code(3), None);
    assert_eq!(Ternary::ALL.map(|weight| weight.to_string()), ["-1", "0", "+1"]);
    // Counting by table agrees with decoding, over every byte without a 3.
    let bytes: Vec<u8> = (0..=255_u8).filter(|byte| byte & (byte >> 1) & 0x55 == 0).collect();
    assert_eq!(bytes.len(), 81);
    let scale = TernaryScale::new(FloatFormat::BF16, &[0, 0]);
    let matrix = TernaryMatrix::new(4, bytes.len(), &bytes, scale).expect("no code 3");
    let mut counts = TernaryCounts::default();
    for row in 0..4 {
        for column in 0..bytes.len() {
            match matrix.weight(row, column) {
                Ternary::Negative => counts.negative += 1,
                Ternary::Zero => counts.zero += 1,
                Ternary::Positive => counts.positive += 1,
            }
        }
    }
    assert_eq!(matrix.counts(), counts);
    assert_eq!(counts, TernaryCounts { negative: 108, zero: 108, positive: 108 });
}

#[test]
fn a_byte_with_the_code_three_is_refused_with_its_matrix_row_and_column() {
    let config = config();
    let name = matrix_name(BitNetMatrix::Gate, 1);
    let (rows, columns) = BitNetMatrix::Gate.size(&config.shape);
    let quarter = rows / 4;
    // Packed row 1, column 5, field 2: row 2 · quarter + 1.
    let written = changed(&name, |tensor| tensor.bytes[columns + 5] |= 0b11 << 4);
    let bytes = file_of(&written);
    let file = read_safetensors(&bytes).expect("well formed");
    let offset = file.get(&name).expect("in").offset() + columns as u64 + 5;
    assert_eq!(
        BitNetTensors::new(&config, &Checkpoint::single(&file)),
        Err(BitNetTensorsError::NotTernary {
            name: name.clone(),
            row: 2 * quarter + 1,
            column: 5,
            file: "model.safetensors".into(),
            offset,
        })
    );
    // The first byte with a 3, and its lowest field with one.
    let written = changed(&name, |tensor| {
        tensor.bytes[columns + 5] = 0xff;
        tensor.bytes[2 * columns] = 0xff;
    });
    assert!(matches!(
        read(&written),
        Err(BitNetTensorsError::NotTernary { row, column: 5, .. }) if row == 1
    ));
}

#[test]
fn a_packed_matrix_must_be_bytes_a_quarter_of_its_rows_high() {
    let name = matrix_name(BitNetMatrix::Query, 0);
    let unpacked = changed(&name, |tensor| {
        tensor.shape = vec![8, 8];
        tensor.bytes = vec![0x55; 64];
    });
    assert_eq!(
        read(&unpacked),
        Err(BitNetTensorsError::NotAQuarter { name: name.clone(), matrix_rows: 8, found: 8 })
    );
    let narrow = changed(&name, |tensor| {
        tensor.shape = vec![2, 7];
        tensor.bytes.truncate(14);
    });
    assert_eq!(
        read(&narrow),
        Err(BitNetTensorsError::WrongShape {
            name: name.clone(),
            expected: vec![2, 8],
            found: vec![2, 7]
        })
    );
    let flat = changed(&name, |tensor| tensor.shape = vec![16]);
    assert!(matches!(read(&flat), Err(BitNetTensorsError::WrongShape { .. })));
    let signed = changed(&name, |tensor| tensor.dtype = Dtype::I8);
    assert_eq!(read(&signed), Err(BitNetTensorsError::NotPacked { name, dtype: Dtype::I8 }));
}

#[test]
fn a_scale_must_be_one_finite_float_that_is_not_negative() {
    let name = scale_name(BitNetMatrix::Value, 1);
    for (bits, value) in [(0x7f80_u16, f32::INFINITY), (0xbf00, -0.5)] {
        let written = changed(&name, |tensor| tensor.bytes = bits.to_le_bytes().to_vec());
        let bytes = file_of(&written);
        let file = read_safetensors(&bytes).expect("well formed");
        let offset = file.get(&name).expect("in").offset();
        assert_eq!(
            BitNetTensors::new(&config(), &Checkpoint::single(&file)),
            Err(BitNetTensorsError::InvalidScale {
                name: name.clone(),
                value,
                file: "model.safetensors".into(),
                offset,
            })
        );
    }
    let not_a_number = changed(&name, |tensor| tensor.bytes = 0x7fc0_u16.to_le_bytes().to_vec());
    assert!(matches!(
        read(&not_a_number),
        Err(BitNetTensorsError::InvalidScale { value, .. }) if value.is_nan()
    ));
    let two = changed(&name, |tensor| {
        tensor.shape = vec![2];
        tensor.bytes = vec![0x80, 0x3f, 0x80, 0x3f];
    });
    assert_eq!(
        read(&two),
        Err(BitNetTensorsError::WrongShape {
            name: name.clone(),
            expected: vec![1],
            found: vec![2]
        })
    );
    let scalar = changed(&name, |tensor| tensor.shape = vec![]);
    assert!(
        matches!(read(&scalar), Err(BitNetTensorsError::WrongShape { found, .. }) if found.is_empty())
    );
    let bytes = changed(&name, |tensor| {
        tensor.dtype = Dtype::U8;
        tensor.bytes.truncate(1);
    });
    assert_eq!(read(&bytes), Err(BitNetTensorsError::NotFloat { name, dtype: Dtype::U8 }));
}

#[test]
fn every_weight_must_be_there_and_every_tensor_a_weight() {
    for name in [
        EMBEDDING.to_owned(),
        FINAL_NORM.to_owned(),
        norm_name(BitNetNorm::FeedForwardSub, 1),
        matrix_name(BitNetMatrix::Key, 0),
        scale_name(BitNetMatrix::Up, 1),
    ] {
        let written: Vec<Written> =
            checkpoint_tensors().into_iter().filter(|tensor| tensor.name != name).collect();
        assert_eq!(read(&written), Err(BitNetTensorsError::Missing { name }));
    }
    let mut written = checkpoint_tensors();
    written.push(Written {
        name: "lm_head.weight".into(),
        dtype: Dtype::BF16,
        shape: vec![SIZES.vocabulary, SIZES.width],
        bytes: vec![0; 2 * SIZES.vocabulary * SIZES.width],
    });
    written.sort_by(|left, right| left.name.cmp(&right.name));
    assert_eq!(read(&written), Err(BitNetTensorsError::Unread { name: "lm_head.weight".into() }));
    let name = norm_name(BitNetNorm::FeedForwardSub, 0);
    let narrow = changed(&name, |tensor| {
        tensor.shape = vec![8];
        tensor.bytes.truncate(16);
    });
    assert_eq!(
        read(&narrow),
        Err(BitNetTensorsError::WrongShape { name, expected: vec![12], found: vec![8] })
    );
    let integers = changed(EMBEDDING, |tensor| tensor.dtype = Dtype::I16);
    assert_eq!(
        read(&integers),
        Err(BitNetTensorsError::NotFloat { name: EMBEDDING.into(), dtype: Dtype::I16 })
    );
}

#[test]
fn an_element_that_is_not_finite_is_refused_where_it_stands() {
    let written = changed(EMBEDDING, |tensor| {
        let at = 2 * (4 * SIZES.width + 6);
        tensor.bytes[at..at + 2].copy_from_slice(&0xff80_u16.to_le_bytes());
    });
    let bytes = file_of(&written);
    let file = read_safetensors(&bytes).expect("well formed");
    let tensors = BitNetTensors::new(&config(), &Checkpoint::single(&file)).expect("accounted for");
    let offset = file.get(EMBEDDING).expect("in").offset() + 2 * (4 * SIZES.width + 6) as u64;
    let mut row = vec![0.0; SIZES.width];
    assert_eq!(tensors.embedding().read_row(3, &mut row), Ok(()));
    assert_eq!(
        tensors.embedding().read_row(4, &mut row),
        Err(BitNetTensorsError::NotFinite {
            name: EMBEDDING.into(),
            row: 4,
            column: 6,
            file: "model.safetensors".into(),
            offset,
        })
    );
}

#[test]
fn a_sharded_checkpoint_reads_as_the_one_file_does() {
    let written = checkpoint_tensors();
    let files = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"];
    let place = |index: usize| index % 2;
    let shards: Vec<Vec<u8>> = (0..2)
        .map(|number| {
            let shard: Vec<Written> = written
                .iter()
                .enumerate()
                .filter(|&(index, _)| place(index) == number)
                .map(|(_, tensor)| tensor.clone())
                .collect();
            file_of(&shard)
        })
        .collect();
    let total: usize = written.iter().map(|tensor| tensor.bytes.len()).sum();
    let map: Vec<String> = written
        .iter()
        .enumerate()
        .map(|(index, tensor)| format!("\"{}\": \"{}\"", tensor.name, files[place(index)]))
        .collect();
    let index_text = format!(
        "{{\"metadata\": {{\"total_size\": {total}}}, \"weight_map\": {{{}}}}}",
        map.join(", ")
    );
    let index = read_index(index_text.as_bytes()).expect("an index");
    let read: Vec<_> =
        shards.iter().map(|shard| read_safetensors(shard).expect("well formed")).collect();
    let checkpoint = Checkpoint::sharded(&index, &read).expect("the files agree");
    let sharded = BitNetTensors::new(&config(), &checkpoint).expect("accounted for");
    let single_bytes = file_of(&written);
    let single_file = read_safetensors(&single_bytes).expect("well formed");
    let single =
        BitNetTensors::new(&config(), &Checkpoint::single(&single_file)).expect("accounted for");
    for (left, right) in sharded.layers().iter().zip(single.layers()) {
        for matrix in BitNetMatrix::ALL {
            assert_eq!(left.matrix(matrix).packed(), right.matrix(matrix).packed());
            assert_eq!(left.matrix(matrix).scale(), right.matrix(matrix).scale());
        }
    }
    let embedding_file =
        files[place(written.iter().position(|tensor| tensor.name == EMBEDDING).expect("in"))];
    assert_eq!(sharded.embedding().file(), embedding_file);
}

#[test]
fn bitnet_errors_say_what_and_where_in_words() {
    let cases = [
        (BitNetTensorsError::Missing { name: "t".into() }, "the checkpoint has no tensor \"t\""),
        (
            BitNetTensorsError::NotAQuarter { name: "q".into(), matrix_rows: 8, found: 8 },
            "the packed matrix \"q\" has 8 rows, where four weights to a byte make a quarter of the matrix's 8",
        ),
        (
            BitNetTensorsError::NotPacked { name: "q".into(), dtype: Dtype::I8 },
            "the packed matrix \"q\" has elements of type I8, where four weights pack into a byte of type U8",
        ),
        (
            BitNetTensorsError::NotTernary {
                name: "q".into(),
                row: 5,
                column: 2,
                file: "model.safetensors".into(),
                offset: 99,
            },
            "at byte 99 of model.safetensors, the weight of row 5 and column 2 of the packed matrix \"q\" has the code 3, which stands for no weight",
        ),
        (
            BitNetTensorsError::InvalidScale {
                name: "s".into(),
                value: -0.5,
                file: "model.safetensors".into(),
                offset: 12,
            },
            "at byte 12 of model.safetensors, the scale \"s\" is -0.5, where a scale is a finite mean magnitude",
        ),
    ];
    for (error, words) in cases {
        assert_eq!(error.to_string(), words);
    }
}
