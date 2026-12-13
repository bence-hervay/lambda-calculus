use super::*;
use crate::json::{JsonErrorKind, Kind};
use crate::model::{Classifier, Constants, Sizes, Tensor, TokenId};
use crate::safetensors::{Dtype, TensorToWrite, read as read_safetensors, write_safetensors};

/// The configuration of a model of `sizes`, its other fields those of the
/// file of `SmolLM2-135M`, with `extra` members added at the end.
pub(super) fn config_text(sizes: Sizes, tied: bool, extra: &str) -> String {
    format!(
        r#"{{
  "architectures": ["LlamaForCausalLM"],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "bos_token_id": 0,
  "eos_token_id": 0,
  "hidden_act": "silu",
  "hidden_size": {width},
  "initializer_range": 0.041666666666666664,
  "intermediate_size": {hidden},
  "is_llama_config": true,
  "max_position_embeddings": {context},
  "model_type": "llama",
  "num_attention_heads": {heads},
  "num_hidden_layers": {layers},
  "num_key_value_heads": {key_value_heads},
  "pretraining_tp": 1,
  "rms_norm_eps": 1e-05,
  "rope_interleaved": false,
  "rope_scaling": null,
  "rope_theta": 100000,
  "tie_word_embeddings": {tied},
  "torch_dtype": "bfloat16",
  "transformers_version": "4.40.1",
  "use_cache": true,
  "vocab_size": {vocabulary}{extra}
}}"#,
        width = sizes.width,
        hidden = sizes.hidden,
        context = sizes.context,
        heads = sizes.heads,
        layers = sizes.layers,
        key_value_heads = sizes.key_value_heads,
        vocabulary = sizes.vocabulary,
    )
}

pub(super) const SIZES: Sizes = Sizes {
    width: 8,
    hidden: 12,
    layers: 2,
    heads: 2,
    key_value_heads: 1,
    vocabulary: 10,
    context: 16,
};

pub(super) fn config(text: &str) -> LlamaConfig {
    read_config(text.as_bytes()).expect("a config the reader takes")
}

fn refused(text: &str) -> ConfigError {
    read_config(text.as_bytes()).expect_err("a config the reader refuses")
}

/// The field error of reading `text`.
fn field_error(text: &str) -> FieldError {
    match refused(text) {
        ConfigError::Field(error) => error,
        other => panic!("not a field's error: {other}"),
    }
}

/// A text with `from` replaced by `to`, which must be in it.
fn with(text: &str, from: &str, to: &str) -> String {
    assert!(text.contains(from), "{from:?} in the text");
    text.replacen(from, to, 1)
}

#[test]
fn a_config_like_smollm2s_gives_its_shape_and_constants() {
    let read = config(&config_text(SIZES, true, ""));
    assert_eq!(read.shape.width(), 8);
    assert_eq!(read.shape.hidden(), 12);
    assert_eq!(read.shape.layers(), 2);
    assert_eq!(read.shape.heads(), 2);
    assert_eq!(read.shape.key_value_heads(), 1);
    assert_eq!(read.shape.vocabulary(), 10);
    assert_eq!(read.shape.context(), 16);
    assert_eq!(read.constants, Constants { norm_epsilon: 1e-5, rotary_base: 100_000.0 });
    assert!(read.tied_embeddings);
    assert_eq!(read.beginning, Some(TokenId::new(0)));
    assert_eq!(read.ends, [TokenId::new(0)]);
}

#[test]
fn fields_left_out_take_the_documented_defaults() {
    let mut text = config_text(SIZES, true, "");
    for line in [
        "  \"num_key_value_heads\": 1,\n",
        "  \"rope_theta\": 100000,\n",
        "  \"tie_word_embeddings\": true,\n",
        "  \"hidden_act\": \"silu\",\n",
        "  \"attention_bias\": false,\n",
        "  \"rope_scaling\": null,\n",
        "  \"bos_token_id\": 0,\n",
        "  \"eos_token_id\": 0,\n",
    ] {
        text = with(&text, line, "");
    }
    let read = config(&text);
    assert_eq!(read.shape.key_value_heads(), 2);
    assert_eq!(read.constants.rotary_base, Constants::LLAMA.rotary_base);
    assert!(!read.tied_embeddings);
    assert_eq!((read.beginning, read.ends.len()), (None, 0));
}

#[test]
fn the_tokens_that_end_a_sequence_may_be_a_list() {
    let text =
        with(&config_text(SIZES, true, ""), "\"eos_token_id\": 0", "\"eos_token_id\": [1, 9]");
    assert_eq!(config(&text).ends, [TokenId::new(1), TokenId::new(9)]);
    let text =
        with(&config_text(SIZES, true, ""), "\"eos_token_id\": 0", "\"eos_token_id\": [1, 10]");
    let error = field_error(&text);
    assert_eq!(error.field, "eos_token_id[1]");
    assert_eq!(error.kind, FieldErrorKind::OutOfRange { wanted: "a token of the vocabulary" });
}

#[test]
fn a_head_width_given_must_be_the_width_over_the_heads() {
    let text = config_text(SIZES, true, ",\n  \"head_dim\": 4");
    assert_eq!(config(&text).shape.head_width(), 4);
    let text = config_text(SIZES, true, ",\n  \"head_dim\": 8");
    let error = field_error(&text);
    assert_eq!(error.field, "head_dim");
    assert!(matches!(
        error.kind,
        FieldErrorKind::Unsupported { supported: "the width over the heads", .. }
    ));
}

#[test]
fn what_the_forward_pass_does_not_compute_is_refused_by_field() {
    let base = config_text(SIZES, true, "");
    let cases = [
        (
            r#""architectures": ["LlamaForCausalLM"]"#,
            r#""architectures": ["MistralForCausalLM"]"#,
            "architectures",
        ),
        (
            r#""architectures": ["LlamaForCausalLM"]"#,
            r#""architectures": ["LlamaForCausalLM", "X"]"#,
            "architectures",
        ),
        (r#""model_type": "llama""#, r#""model_type": "mistral""#, "model_type"),
        (r#""hidden_act": "silu""#, r#""hidden_act": "gelu""#, "hidden_act"),
        (
            r#""rope_scaling": null"#,
            r#""rope_scaling": {"type": "linear", "factor": 2.0}"#,
            "rope_scaling",
        ),
        (r#""pretraining_tp": 1"#, r#""pretraining_tp": 2"#, "pretraining_tp"),
        (r#""attention_bias": false"#, r#""attention_bias": true"#, "attention_bias"),
        (r#""rope_interleaved": false"#, r#""rope_interleaved": true"#, "rope_interleaved"),
    ];
    for (from, to, field) in cases {
        let text = with(&base, from, to);
        let error = field_error(&text);
        assert_eq!(error.field, field, "{to}");
        assert!(matches!(error.kind, FieldErrorKind::Unsupported { .. }), "{to}: {error}");
        assert_eq!(
            error.offset,
            text.find(to).expect("there") as u64 + to.find(':').expect("a colon") as u64 + 2
        );
    }
    let error = field_error(&config_text(SIZES, true, ",\n  \"mlp_bias\": true"));
    assert_eq!(error.field, "mlp_bias");
}

#[test]
fn a_field_the_reader_does_not_know_is_refused_where_its_key_stands() {
    let text = config_text(SIZES, true, ",\n  \"sliding_window\": 4096");
    let error = field_error(&text);
    assert_eq!(error.field, "sliding_window");
    assert_eq!(error.kind, FieldErrorKind::Unknown);
    assert_eq!(error.offset, text.find("\"sliding_window\"").expect("there") as u64);
}

#[test]
fn a_missing_or_mistyped_size_is_refused() {
    let text = with(&config_text(SIZES, true, ""), "  \"hidden_size\": 8,\n", "");
    let error = field_error(&text);
    assert_eq!(
        (error.field.as_str(), error.offset, &error.kind),
        ("hidden_size", 0, &FieldErrorKind::Missing)
    );
    let text = with(&config_text(SIZES, true, ""), "\"hidden_size\": 8", "\"hidden_size\": \"8\"");
    assert_eq!(
        field_error(&text).kind,
        FieldErrorKind::WrongKind { expected: Kind::Number, found: Kind::String }
    );
    let text = with(&config_text(SIZES, true, ""), "\"hidden_size\": 8", "\"hidden_size\": 8.5");
    assert_eq!(
        field_error(&text).kind,
        FieldErrorKind::OutOfRange { wanted: "a whole number of things" }
    );
    let text =
        with(&config_text(SIZES, true, ""), "\"rms_norm_eps\": 1e-05", "\"rms_norm_eps\": 1e99");
    assert_eq!(
        field_error(&text).kind,
        FieldErrorKind::OutOfRange { wanted: "a finite 32-bit float" }
    );
    let text = with(
        &config_text(SIZES, true, ""),
        "\"tie_word_embeddings\": true",
        "\"tie_word_embeddings\": 1",
    );
    assert_eq!(
        field_error(&text).kind,
        FieldErrorKind::WrongKind { expected: Kind::Bool, found: Kind::Number }
    );
    let text = with(&config_text(SIZES, true, ""), "\"bos_token_id\": 0", "\"bos_token_id\": 10");
    assert_eq!(field_error(&text).field, "bos_token_id");
}

#[test]
fn sizes_that_make_no_model_and_text_that_is_not_json_are_refused() {
    let text = with(
        &config_text(SIZES, true, ""),
        "\"num_attention_heads\": 2",
        "\"num_attention_heads\": 3",
    );
    assert!(matches!(
        refused(&text),
        ConfigError::Shape(crate::ShapeError::HeadsDoNotDivideWidth { .. })
    ));
    let error = refused("{\"architectures\": [}");
    assert!(
        matches!(error, ConfigError::Json(ref json) if json.offset == 19 && matches!(json.kind, JsonErrorKind::Unexpected { .. }))
    );
    let error = field_error("[]");
    assert_eq!(
        error.kind,
        FieldErrorKind::WrongKind { expected: Kind::Object, found: Kind::Array }
    );
}

#[test]
fn a_config_error_says_what_and_where_in_words() {
    let text = config_text(SIZES, true, ",\n  \"sliding_window\": 4096");
    let offset = text.find("\"sliding_window\"").expect("there");
    assert_eq!(
        refused(&text).to_string(),
        format!(
            "config.json: at byte {offset}, the field sliding_window is unknown, and ignoring it \
             might change what the file means"
        )
    );
    let text =
        with(&config_text(SIZES, true, ""), r#""hidden_act": "silu""#, r#""hidden_act": "gelu""#);
    let offset = text.find("\"gelu\"").expect("there");
    assert_eq!(
        refused(&text).to_string(),
        format!(
            "config.json: at byte {offset}, the field hidden_act is \"gelu\", where the reader takes only \"silu\""
        )
    );
}

/// The value of element `element` of the `index`-th tensor written: a
/// multiple of 1/64 between −2 and 2, which every float format holds
/// exactly.
fn element(index: usize, element: usize) -> f32 {
    ((index * 37 + element * 11) % 257) as f32 / 64.0 - 2.0
}

/// The bytes of `values` in `dtype`, each held exactly.
fn encode(values: &[f32], dtype: Dtype) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&value| match dtype {
            Dtype::F32 => value.to_le_bytes().to_vec(),
            Dtype::BF16 => ((value.to_bits() >> 16) as u16).to_le_bytes().to_vec(),
            Dtype::F16 => {
                let bits = value.to_bits();
                let half = if value == 0.0 {
                    (bits >> 16) as u16
                } else {
                    let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
                    (((bits >> 16) & 0x8000) | ((exponent as u32) << 10) | ((bits >> 13) & 0x3ff))
                        as u16
                };
                half.to_le_bytes().to_vec()
            }
            other => panic!("no encoding for {other}"),
        })
        .collect()
}

/// A tensor of the checkpoint: its name, shape and values.
pub(super) struct Written {
    pub(super) name: String,
    shape: Vec<usize>,
    pub(super) values: Vec<f32>,
    dtype: Dtype,
}

/// The tensors of a checkpoint of a model of `sizes`, every element
/// distinct by [`element`], in the file's order: sorted by name, as the
/// files on Hugging Face are.
pub(super) fn tensors(sizes: Sizes, tied: bool, dtype: Dtype) -> Vec<Written> {
    let shape = crate::Shape::new(sizes).expect("a shape");
    let mut list: Vec<(String, Vec<usize>)> =
        vec![("model.embed_tokens.weight".into(), vec![sizes.vocabulary, sizes.width])];
    for layer in 0..sizes.layers {
        let name = |part: &str| format!("model.layers.{layer}.{part}.weight");
        list.push((name("input_layernorm"), vec![sizes.width]));
        list.push((name("self_attn.q_proj"), vec![sizes.width, sizes.width]));
        list.push((name("self_attn.k_proj"), vec![shape.key_value_width(), sizes.width]));
        list.push((name("self_attn.v_proj"), vec![shape.key_value_width(), sizes.width]));
        list.push((name("self_attn.o_proj"), vec![sizes.width, sizes.width]));
        list.push((name("post_attention_layernorm"), vec![sizes.width]));
        list.push((name("mlp.gate_proj"), vec![sizes.hidden, sizes.width]));
        list.push((name("mlp.up_proj"), vec![sizes.hidden, sizes.width]));
        list.push((name("mlp.down_proj"), vec![sizes.width, sizes.hidden]));
    }
    list.push(("model.norm.weight".into(), vec![sizes.width]));
    if !tied {
        list.push(("lm_head.weight".into(), vec![sizes.vocabulary, sizes.width]));
    }
    list.sort();
    list.into_iter()
        .enumerate()
        .map(|(index, (name, shape))| {
            let count: usize = shape.iter().product();
            let values = (0..count).map(|entry| element(index, entry)).collect();
            Written { name, shape, values, dtype }
        })
        .collect()
}

pub(super) fn file_of(written: &[Written]) -> Vec<u8> {
    let bytes: Vec<Vec<u8>> =
        written.iter().map(|tensor| encode(&tensor.values, tensor.dtype)).collect();
    let to_write: Vec<TensorToWrite<'_>> = written
        .iter()
        .zip(&bytes)
        .map(|(tensor, bytes)| TensorToWrite {
            name: &tensor.name,
            dtype: tensor.dtype,
            shape: &tensor.shape,
            bytes,
        })
        .collect();
    write_safetensors(&[("format", "pt")], &to_write)
}

/// The values of the written tensor named `name`.
fn values<'a>(written: &'a [Written], name: &str) -> &'a [f32] {
    &written.iter().find(|tensor| tensor.name == name).expect("written").values
}

#[test]
fn a_checkpoint_reads_into_a_float_model_with_query_and_key_rows_reordered() {
    for (tied, dtype) in [(true, Dtype::BF16), (false, Dtype::F32), (true, Dtype::F16)] {
        let config = config(&config_text(SIZES, tied, ""));
        let written = tensors(SIZES, tied, dtype);
        let bytes = file_of(&written);
        let file = read_safetensors(&bytes).expect("well formed");
        let tensors = LlamaTensors::new(&config, &Checkpoint::single(&file))
            .expect("every tensor accounted for");
        let model = tensors.float_model(&config).expect("finite");
        assert_eq!(model.constants(), config.constants);
        let weights = model.weights();
        assert_eq!(weights.embedding.entries(), values(&written, "model.embed_tokens.weight"));
        assert_eq!(weights.final_norm, values(&written, "model.norm.weight"));
        match (&weights.classifier, tied) {
            (Classifier::Tied, true) => {}
            (Classifier::Separate(matrix), false) => {
                assert_eq!(matrix.entries(), values(&written, "lm_head.weight"));
            }
            (other, _) => panic!("classifier {other:?} for tied {tied}"),
        }
        let head_width = config.shape.head_width();
        for (layer, weights) in weights.layers.iter().enumerate() {
            let name = |part: &str| format!("model.layers.{layer}.{part}.weight");
            assert_eq!(weights.attention_norm, values(&written, &name("input_layernorm")));
            assert_eq!(weights.value.entries(), values(&written, &name("self_attn.v_proj")));
            assert_eq!(weights.output.entries(), values(&written, &name("self_attn.o_proj")));
            assert_eq!(weights.gate.entries(), values(&written, &name("mlp.gate_proj")));
            assert_eq!(weights.up.entries(), values(&written, &name("mlp.up_proj")));
            assert_eq!(weights.down.entries(), values(&written, &name("mlp.down_proj")));
            assert_eq!(
                weights.feed_forward_norm,
                values(&written, &name("post_attention_layernorm"))
            );
            for (matrix, part) in
                [(&weights.query, "self_attn.q_proj"), (&weights.key, "self_attn.k_proj")]
            {
                let file_values = values(&written, &name(part));
                for row in 0..matrix.rows() {
                    let file_row = pairing::file_row(row, head_width);
                    let columns = matrix.columns();
                    assert_eq!(
                        matrix.row(row),
                        &file_values[file_row * columns..(file_row + 1) * columns]
                    );
                }
            }
        }
    }
}

#[test]
fn each_row_of_the_model_is_traced_to_its_row_in_the_file() {
    let config = config(&config_text(SIZES, true, ""));
    let written = tensors(SIZES, true, Dtype::BF16);
    let bytes = file_of(&written);
    let file = read_safetensors(&bytes).expect("well formed");
    let tensors = LlamaTensors::new(&config, &Checkpoint::single(&file)).expect("accounted for");
    let origin = |tensor, layer, row| tensors.origin(tensor, layer, row);
    let query = "model.layers.1.self_attn.q_proj.weight";
    assert_eq!(origin(Tensor::Query, Some(1), 1), Some(RowOrigin { tensor: query, row: 2 }));
    assert_eq!(origin(Tensor::Query, Some(1), 5), Some(RowOrigin { tensor: query, row: 6 }));
    let key = "model.layers.0.self_attn.k_proj.weight";
    assert_eq!(origin(Tensor::Key, Some(0), 3), Some(RowOrigin { tensor: key, row: 3 }));
    assert_eq!(origin(Tensor::Key, Some(0), 2), Some(RowOrigin { tensor: key, row: 1 }));
    let value = "model.layers.0.self_attn.v_proj.weight";
    assert_eq!(origin(Tensor::Value, Some(0), 2), Some(RowOrigin { tensor: value, row: 2 }));
    let embedding = "model.embed_tokens.weight";
    assert_eq!(origin(Tensor::Classifier, None, 7), Some(RowOrigin { tensor: embedding, row: 7 }));
    let norm = "model.layers.1.post_attention_layernorm.weight";
    assert_eq!(
        origin(Tensor::FeedForwardNorm, Some(1), 0),
        Some(RowOrigin { tensor: norm, row: 0 })
    );
    assert_eq!(origin(Tensor::FeedForwardNorm, Some(1), 1), None);
    assert_eq!(origin(Tensor::Query, Some(2), 0), None);
    assert_eq!(origin(Tensor::Query, None, 0), None);
    assert_eq!(origin(Tensor::Embedding, None, 10), None);
    assert_eq!(origin(Tensor::RotaryCosines, None, 0), None);
    assert_eq!(tensors.rows(Tensor::Down, Some(0)), Some(8));
    assert_eq!(tensors.rows(Tensor::FinalNorm, None), Some(1));
    // A row read on demand is the row the model holds.
    let model = tensors.float_model(&config).expect("finite");
    let mut row = vec![0.0; 8];
    tensors.read_row(Tensor::Query, Some(1), 5, &mut row).expect("finite");
    assert_eq!(row, model.weights().layers[1].query.row(5));
}

#[test]
fn every_tensor_of_the_file_must_be_read_and_every_weight_found() {
    let config_tied = config(&config_text(SIZES, true, ""));
    // A tied model's file with a classifier of its own.
    let bytes = file_of(&tensors(SIZES, false, Dtype::BF16));
    let file = read_safetensors(&bytes).expect("well formed");
    assert_eq!(
        LlamaTensors::new(&config_tied, &Checkpoint::single(&file)).expect_err("unread"),
        TensorsError::Unread { name: "lm_head.weight".into() }
    );
    // An untied model's file without one.
    let config_untied = config(&config_text(SIZES, false, ""));
    let bytes = file_of(&tensors(SIZES, true, Dtype::BF16));
    let file = read_safetensors(&bytes).expect("well formed");
    assert_eq!(
        LlamaTensors::new(&config_untied, &Checkpoint::single(&file)).expect_err("missing"),
        TensorsError::Missing { name: "lm_head.weight".into() }
    );
    // A tensor the model has no use for.
    let mut written = tensors(SIZES, true, Dtype::BF16);
    written.push(Written {
        name: "model.layers.0.self_attn.rotary_emb.inv_freq".into(),
        shape: vec![2],
        values: vec![1.0, 0.5],
        dtype: Dtype::F32,
    });
    let bytes = file_of(&written);
    let file = read_safetensors(&bytes).expect("well formed");
    assert_eq!(
        LlamaTensors::new(&config_tied, &Checkpoint::single(&file)).expect_err("unread"),
        TensorsError::Unread { name: "model.layers.0.self_attn.rotary_emb.inv_freq".into() }
    );
    // A layer too few.
    let mut written = tensors(SIZES, true, Dtype::BF16);
    written.retain(|tensor| !tensor.name.starts_with("model.layers.1.mlp.up_proj"));
    let bytes = file_of(&written);
    let file = read_safetensors(&bytes).expect("well formed");
    assert_eq!(
        LlamaTensors::new(&config_tied, &Checkpoint::single(&file)).expect_err("missing"),
        TensorsError::Missing { name: "model.layers.1.mlp.up_proj.weight".into() }
    );
}

#[test]
fn a_tensor_of_the_wrong_shape_or_type_is_refused() {
    let config = config(&config_text(SIZES, true, ""));
    let mut written = tensors(SIZES, true, Dtype::BF16);
    let key = written
        .iter_mut()
        .find(|tensor| tensor.name == "model.layers.0.self_attn.k_proj.weight")
        .expect("key");
    key.shape = vec![8, 4];
    let bytes = file_of(&written);
    let file = read_safetensors(&bytes).expect("well formed");
    assert_eq!(
        LlamaTensors::new(&config, &Checkpoint::single(&file)).expect_err("wrong shape"),
        TensorsError::WrongShape {
            name: "model.layers.0.self_attn.k_proj.weight".into(),
            expected: vec![4, 8],
            found: vec![8, 4]
        }
    );
    let mut written = tensors(SIZES, true, Dtype::BF16);
    let norm = written.iter_mut().find(|tensor| tensor.name == "model.norm.weight").expect("norm");
    norm.dtype = Dtype::F32;
    let mut bytes_list: Vec<Vec<u8>> =
        written.iter().map(|tensor| encode(&tensor.values, tensor.dtype)).collect();
    let position =
        written.iter().position(|tensor| tensor.name == "model.norm.weight").expect("norm");
    bytes_list[position] = vec![0; 8];
    let to_write: Vec<TensorToWrite<'_>> = written
        .iter()
        .zip(&bytes_list)
        .map(|(tensor, bytes)| TensorToWrite {
            name: &tensor.name,
            dtype: if tensor.name == "model.norm.weight" { Dtype::I8 } else { tensor.dtype },
            shape: &tensor.shape,
            bytes,
        })
        .collect();
    let bytes = write_safetensors(&[], &to_write);
    let file = read_safetensors(&bytes).expect("well formed");
    assert_eq!(
        LlamaTensors::new(&config, &Checkpoint::single(&file)).expect_err("not a float"),
        TensorsError::NotFloat { name: "model.norm.weight".into(), dtype: Dtype::I8 }
    );
}

#[test]
fn an_element_that_is_not_finite_is_refused_where_it_stands() {
    let config = config(&config_text(SIZES, true, ""));
    let mut written = tensors(SIZES, true, Dtype::BF16);
    let gate = written
        .iter_mut()
        .find(|tensor| tensor.name == "model.layers.1.mlp.gate_proj.weight")
        .expect("gate");
    gate.values[2 * 8 + 3] = f32::INFINITY;
    let bytes = file_of(&written);
    let file = read_safetensors(&bytes).expect("well formed");
    let offset =
        file.get("model.layers.1.mlp.gate_proj.weight").expect("gate").offset() + (2 * 8 + 3) * 2;
    let tensors = LlamaTensors::new(&config, &Checkpoint::single(&file)).expect("accounted for");
    let error = tensors.float_model(&config).expect_err("not finite");
    assert_eq!(
        error,
        TensorsError::NotFinite {
            name: "model.layers.1.mlp.gate_proj.weight".into(),
            row: 2,
            column: 3,
            file: "model.safetensors".into(),
            offset
        }
    );
    assert_eq!(
        error.to_string(),
        format!(
            "at byte {offset} of model.safetensors, the element of row 2 and column 3 of the \
             tensor \"model.layers.1.mlp.gate_proj.weight\" is not finite"
        )
    );
}

#[test]
fn every_weight_read_has_a_name_in_the_file() {
    assert_eq!(file_name(Tensor::Embedding, None).as_deref(), Some("model.embed_tokens.weight"));
    assert_eq!(
        file_name(Tensor::Gate, Some(3)).as_deref(),
        Some("model.layers.3.mlp.gate_proj.weight")
    );
    assert_eq!(file_name(Tensor::Gate, None), None);
    assert_eq!(file_name(Tensor::RotarySines, None), None);
}

/// The rows of the written tensor named `name`, in the file's order.
fn rows_of<'a>(written: &'a [Written], name: &str) -> (usize, &'a [f32]) {
    let tensor = written.iter().find(|tensor| tensor.name == name).expect("written");
    (tensor.values.len() / tensor.shape[0], &tensor.values)
}

fn multiply(written: &[Written], name: &str, input: &[f64]) -> Vec<f64> {
    let (columns, entries) = rows_of(written, name);
    entries
        .chunks_exact(columns)
        .map(|row| row.iter().zip(input).map(|(w, x)| f64::from(*w) * x).sum())
        .collect()
}

fn norm(written: &[Written], name: &str, input: &[f64], epsilon: f64) -> Vec<f64> {
    let gains = values(written, name);
    let mean = input.iter().map(|x| x * x).sum::<f64>() / input.len() as f64;
    let reciprocal = 1.0 / (mean + epsilon).sqrt();
    input.iter().zip(gains).map(|(x, g)| f64::from(*g) * x * reciprocal).collect()
}

/// Turns entry `i` of each head with entry `i + d/2`, as the checkpoint
/// was trained to.
fn rotate_halves(vector: &mut [f64], head_width: usize, position: usize, base: f64) {
    let half = head_width / 2;
    for head in vector.chunks_exact_mut(head_width) {
        for i in 0..half {
            let angle = position as f64 * base.powf(-((2 * i) as f64) / head_width as f64);
            let (a, b) = (head[i], head[i + half]);
            head[i] = a * angle.cos() - b * angle.sin();
            head[i + half] = a * angle.sin() + b * angle.cos();
        }
    }
}

/// The logits of each of `tokens` by a forward pass of a Llama written
/// from its definition, in `f64`, on the file's own rows in the file's
/// order, the halves of each head paired: what the reordering must agree
/// with.
fn reference_logits(written: &[Written], config: &LlamaConfig, tokens: &[usize]) -> Vec<Vec<f64>> {
    let shape = config.shape;
    let (width, head_width) = (shape.width(), shape.head_width());
    let epsilon = f64::from(config.constants.norm_epsilon);
    let base = f64::from(config.constants.rotary_base);
    let mut keys = vec![Vec::new(); shape.layers()];
    let mut values_cache: Vec<Vec<Vec<f64>>> = vec![Vec::new(); shape.layers()];
    let embedding = values(written, "model.embed_tokens.weight");
    let mut all = Vec::new();
    for (position, &token) in tokens.iter().enumerate() {
        let mut x: Vec<f64> =
            embedding[token * width..(token + 1) * width].iter().map(|&e| f64::from(e)).collect();
        for layer in 0..shape.layers() {
            let name = |part: &str| format!("model.layers.{layer}.{part}.weight");
            let h = norm(written, &name("input_layernorm"), &x, epsilon);
            let mut query = multiply(written, &name("self_attn.q_proj"), &h);
            let mut key = multiply(written, &name("self_attn.k_proj"), &h);
            rotate_halves(&mut query, head_width, position, base);
            rotate_halves(&mut key, head_width, position, base);
            keys[layer].push(key);
            values_cache[layer].push(multiply(written, &name("self_attn.v_proj"), &h));
            let mut attended = vec![0.0; width];
            for head in 0..shape.heads() {
                let shared = (head / shape.group()) * head_width;
                let query = &query[head * head_width..(head + 1) * head_width];
                let scores: Vec<f64> = keys[layer]
                    .iter()
                    .map(|key: &Vec<f64>| {
                        let dot: f64 = query.iter().zip(&key[shared..]).map(|(a, b)| a * b).sum();
                        dot / (head_width as f64).sqrt()
                    })
                    .collect();
                let greatest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> =
                    scores.iter().map(|score| (score - greatest).exp()).collect();
                let total: f64 = weights.iter().sum();
                for (weight, value) in weights.iter().zip(&values_cache[layer]) {
                    for entry in 0..head_width {
                        attended[head * head_width + entry] +=
                            weight / total * value[shared + entry];
                    }
                }
            }
            let projected = multiply(written, &name("self_attn.o_proj"), &attended);
            x.iter_mut().zip(projected).for_each(|(x, o)| *x += o);
            let h = norm(written, &name("post_attention_layernorm"), &x, epsilon);
            let gate = multiply(written, &name("mlp.gate_proj"), &h);
            let up = multiply(written, &name("mlp.up_proj"), &h);
            let gated: Vec<f64> =
                gate.iter().zip(&up).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            let down = multiply(written, &name("mlp.down_proj"), &gated);
            x.iter_mut().zip(down).for_each(|(x, d)| *x += d);
        }
        let x = norm(written, "model.norm.weight", &x, epsilon);
        all.push(multiply(written, "model.embed_tokens.weight", &x));
    }
    all
}

#[test]
fn the_float_pass_on_the_model_read_gives_the_logits_of_the_checkpoint_run_as_trained() {
    let sizes = Sizes {
        width: 16,
        hidden: 24,
        layers: 2,
        heads: 4,
        key_value_heads: 2,
        vocabulary: 12,
        context: 16,
    };
    let config = config(&config_text(sizes, true, ""));
    let mut generator = crate::sampling::SplitMix64::new(7);
    let mut written = tensors(sizes, true, Dtype::F32);
    for tensor in &mut written {
        let norm = tensor.shape.len() == 1;
        for value in &mut tensor.values {
            let draw = (generator.next_unit() * 2.0 - 1.0) as f32;
            *value = if norm { 1.0 + 0.2 * draw } else { 0.4 * draw };
        }
    }
    let bytes = file_of(&written);
    let file = read_safetensors(&bytes).expect("well formed");
    let model = LlamaTensors::new(&config, &Checkpoint::single(&file))
        .expect("accounted for")
        .float_model(&config)
        .expect("finite");
    let tokens = [3, 1, 4, 1, 5, 9, 2, 6];
    let reference = reference_logits(&written, &config, &tokens);
    let mut forward = crate::FloatForward::new(&model);
    for (position, (&token, expected)) in tokens.iter().zip(&reference).enumerate() {
        let logits = forward.step(TokenId::new(token as u32)).expect("a step");
        for (ours, expected) in logits.iter().zip(expected) {
            assert!(
                (f64::from(*ours) - expected).abs() < 1e-4,
                "position {position}: {ours} against {expected}"
            );
        }
    }
    // Without the reordering the pass turns other pairs, and the logits
    // part from the second position on: the test can tell.
    let mut unordered = model.weights().clone();
    for (layer, weights) in unordered.layers.iter_mut().enumerate() {
        let name = |part: &str| format!("model.layers.{layer}.{part}.weight");
        weights.query =
            crate::FloatMatrix::new(16, 16, values(&written, &name("self_attn.q_proj")).to_vec())
                .expect("16 × 16");
        weights.key =
            crate::FloatMatrix::new(8, 16, values(&written, &name("self_attn.k_proj")).to_vec())
                .expect("8 × 16");
    }
    let unordered =
        crate::FloatModel::new(config.shape, config.constants, unordered).expect("fits");
    let mut forward = crate::FloatForward::new(&unordered);
    let largest_difference = tokens
        .iter()
        .zip(&reference)
        .map(|(&token, expected)| {
            let logits = forward.step(TokenId::new(token as u32)).expect("a step");
            logits
                .iter()
                .zip(expected)
                .map(|(ours, expected)| (f64::from(*ours) - expected).abs())
                .fold(0.0, f64::max)
        })
        .fold(0.0, f64::max);
    assert!(largest_difference > 1e-2, "the pairing made no difference: {largest_difference}");
}
