//! The built `lambda-emulate` program, run as a process on model files the
//! tests write: a command of each family, and the statuses it exits with.
//!
//! What the commands compute is tested in the crate on the same kinds of
//! files; these tests are about what only the program has: its command
//! line, its streams and its exit status.

use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

use lambda_cli::ExitStatus::{self, InputOutput, Refused, Success, Usage};
use lambda_emulate::llama2c::{Piece, Pieces, StoredRotary, write_checkpoint, write_tokenizer};
use lambda_emulate::model::{
    Classifier, Constants, FloatMatrix, FloatModel, FloatWeights, LayerWeights, Shape, Sizes,
};
use lambda_emulate::safetensors::{Dtype, TensorToWrite, write_safetensors};
use lambda_emulate::sampling::SplitMix64;

/// Runs the program Cargo built for this test run.
fn run(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_lambda-emulate"))
        .args(arguments)
        .stdin(Stdio::null())
        .output()
        .expect("the program runs")
}

/// What a process that exits with `status` reports, the `lambda`
/// command's statuses being the program's.
fn exited(status: ExitStatus) -> Option<i32> {
    Some(i32::from(status.code()))
}

fn text(bytes: &[u8]) -> &str {
    std::str::from_utf8(bytes).expect("UTF-8")
}

/// A directory of its own for one test, empty when the test starts.
fn scratch(name: &str) -> PathBuf {
    let directory = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("binary").join(name);
    if directory.exists() {
        std::fs::remove_dir_all(&directory).expect("an old scratch directory can be removed");
    }
    std::fs::create_dir_all(&directory).expect("a scratch directory can be created");
    directory
}

fn path(path: &Path) -> &str {
    path.to_str().expect("a scratch path in UTF-8")
}

/// One layer of width eight, two heads sharing a key-value head, eight
/// positions, `vocabulary` tokens, its weights drawn from a fixed seed.
fn model(vocabulary: usize) -> FloatModel {
    let sizes = Sizes {
        width: 8,
        hidden: 12,
        layers: 1,
        heads: 2,
        key_value_heads: 1,
        vocabulary,
        context: 8,
    };
    let shape = Shape::new(sizes).expect("sizes that fit");
    let mut generator = SplitMix64::new(7);
    let mut draw = |rows: usize, columns: usize| {
        let entries =
            (0..rows * columns).map(|_| (generator.next_unit() * 2.0 - 1.0) as f32 / 2.0).collect();
        FloatMatrix::new(rows, columns, entries).expect("rows × columns entries")
    };
    let layer = LayerWeights {
        attention_norm: vec![1.0; 8],
        query: draw(8, 8),
        key: draw(4, 8),
        value: draw(4, 8),
        output: draw(8, 8),
        feed_forward_norm: vec![1.0; 8],
        gate: draw(12, 8),
        up: draw(12, 8),
        down: draw(8, 12),
    };
    let weights = FloatWeights {
        embedding: draw(vocabulary, 8),
        layers: vec![layer],
        final_norm: vec![1.0; 8],
        classifier: Classifier::Tied,
    };
    FloatModel::new(shape, Constants::LLAMA, weights).expect("weights of the shape's sizes")
}

/// llama2.c's three specials, its 256 bytes, then a space, `a`, `b`,
/// ` a`, `ab` and ` ab` as tokens 259 to 264.
fn pieces() -> Pieces {
    let piece = |bytes: &[u8], score| Piece { bytes: bytes.to_vec(), score };
    let mut all = vec![piece(b"<unk>", 0.0), piece(b"\n<s>\n", 0.0), piece(b"\n</s>\n", 0.0)];
    all.extend((0..=u8::MAX).map(|byte| piece(format!("<0x{byte:02X}>").as_bytes(), 0.0)));
    let texts = [(" ", -1.0), ("a", -2.0), ("b", -3.0), (" a", -0.5), ("ab", -0.7), (" ab", -0.6)];
    all.extend(texts.iter().map(|&(text, score)| piece(text.as_bytes(), score)));
    Pieces::new(all, 8).expect("pieces of one to eight bytes")
}

/// A llama2.c checkpoint and tokenizer in `directory`, and their paths.
fn llama2c(directory: &Path) -> (PathBuf, PathBuf) {
    let model = model(265);
    let (pairs, positions) = (2, 8);
    let angle =
        |entry: usize| (entry / pairs) as f32 / 10_000_f32.powf((entry % pairs) as f32 / 2.0);
    let cosines = (0..pairs * positions).map(|entry| angle(entry).cos()).collect();
    let sines = (0..pairs * positions).map(|entry| angle(entry).sin()).collect();
    let rotary = StoredRotary::new(pairs, cosines, sines).expect("whole rows");
    let mut checkpoint = Vec::new();
    write_checkpoint(&model, &rotary, &mut checkpoint).expect("a model the format holds");
    let mut tokenizer = Vec::new();
    write_tokenizer(&pieces(), &mut tokenizer).expect("pieces the format holds");
    let paths = (directory.join("model.bin"), directory.join("tokenizer.bin"));
    std::fs::write(&paths.0, checkpoint).expect("the checkpoint is written");
    std::fs::write(&paths.1, tokenizer).expect("the tokenizer is written");
    paths
}

/// The character a byte-level tokenizer writes `byte` as.
fn byte_level(byte: u8) -> char {
    let printable = |byte: u8| matches!(byte, 33..=126 | 161..=172 | 174..=255);
    if printable(byte) {
        return char::from(byte);
    }
    let before = (0..byte).filter(|&earlier| !printable(earlier)).count();
    char::from_u32(256 + u32::try_from(before).expect("fewer than 256")).expect("a character")
}

/// A byte-level tokenizer without merges: `<|end|>` and `<|start|>`, both
/// special, as 0 and 1, then every byte, in byte order, from 2 on.
fn tokenizer_json() -> String {
    let quoted = |text: &str| format!("{text:?}");
    let mut vocabulary =
        vec![format!("{}: 0", quoted("<|end|>")), format!("{}: 1", quoted("<|start|>"))];
    vocabulary.extend(
        (0..=u8::MAX).map(|byte| {
            format!("{}: {}", quoted(&byte_level(byte).to_string()), 2 + u32::from(byte))
        }),
    );
    let added = |id: u32, content: &str| {
        format!(
            r#"{{"id": {id}, "content": "{content}", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}}"#
        )
    };
    format!(
        r#"{{"version": "1.0", "truncation": null, "padding": null,
  "added_tokens": [{}, {}],
  "normalizer": null,
  "pre_tokenizer": {{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true}},
  "post_processor": null,
  "decoder": {{"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}},
  "model": {{"type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
    "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
    "vocab": {{{}}}, "merges": []}}}}"#,
        added(0, "<|end|>"),
        added(1, "<|start|>"),
        vocabulary.join(", ")
    )
}

/// A Llama's directory as Hugging Face lays it out, in `directory`: its
/// configuration, its checkpoint in `f32` and its tokenizer.
fn llama(directory: &Path) {
    let model = model(258);
    let config = r#"{"architectures": ["LlamaForCausalLM"], "bos_token_id": 1, "eos_token_id": 0,
  "hidden_act": "silu", "hidden_size": 8, "intermediate_size": 12, "max_position_embeddings": 8,
  "model_type": "llama", "num_attention_heads": 2, "num_hidden_layers": 1,
  "num_key_value_heads": 1, "rms_norm_eps": 1e-05, "rope_theta": 10000,
  "tie_word_embeddings": true, "torch_dtype": "float32", "vocab_size": 258}"#;
    let weights = model.weights();
    let layer = &weights.layers[0];
    let named = |name: &str| format!("model.layers.0.{name}.weight");
    let mut tensors: Vec<(String, Vec<usize>, &[f32])> = vec![
        ("model.embed_tokens.weight".into(), vec![258, 8], weights.embedding.entries()),
        ("model.norm.weight".into(), vec![8], &weights.final_norm),
        (named("input_layernorm"), vec![8], &layer.attention_norm),
        (named("post_attention_layernorm"), vec![8], &layer.feed_forward_norm),
    ];
    for (name, matrix) in [
        ("self_attn.q_proj", &layer.query),
        ("self_attn.k_proj", &layer.key),
        ("self_attn.v_proj", &layer.value),
        ("self_attn.o_proj", &layer.output),
        ("mlp.gate_proj", &layer.gate),
        ("mlp.up_proj", &layer.up),
        ("mlp.down_proj", &layer.down),
    ] {
        tensors.push((named(name), vec![matrix.rows(), matrix.columns()], matrix.entries()));
    }
    let bytes: Vec<Vec<u8>> = tensors
        .iter()
        .map(|(_, _, values)| values.iter().flat_map(|value| value.to_le_bytes()).collect())
        .collect();
    let to_write: Vec<TensorToWrite<'_>> = tensors
        .iter()
        .zip(&bytes)
        .map(|((name, shape, _), bytes)| TensorToWrite { name, dtype: Dtype::F32, shape, bytes })
        .collect();
    std::fs::write(directory.join("config.json"), config).expect("the configuration is written");
    std::fs::write(directory.join("model.safetensors"), write_safetensors(&[], &to_write))
        .expect("the checkpoint is written");
    std::fs::write(directory.join("tokenizer.json"), tokenizer_json())
        .expect("the tokenizer is written");
}

#[test]
fn a_llama2c_model_generates_from_its_prompt_and_encodes_lines() {
    let directory = scratch("llama2c");
    let (checkpoint, tokenizer) = llama2c(&directory);
    let (checkpoint, tokenizer) = (path(&checkpoint), path(&tokenizer));
    let generated =
        run(&["llama2c", "generate", checkpoint, tokenizer, "--prompt", "ab", "--steps", "4"]);
    assert_eq!(generated.status.code(), exited(Success), "{}", text(&generated.stderr));
    assert!(text(&generated.stdout).starts_with("ab"), "{}", text(&generated.stdout));
    let lines = directory.join("lines.txt");
    std::fs::write(&lines, "ab\nba\n").expect("the lines are written");
    let encoded = run(&["llama2c", "encode", tokenizer, "265", path(&lines)]);
    assert_eq!(encoded.status.code(), exited(Success), "{}", text(&encoded.stderr));
    assert_eq!(text(&encoded.stdout), "1 264\n1 259 261 260\n");
}

#[test]
fn a_llama_from_its_directory_encodes_and_generates() {
    let directory = scratch("llama");
    llama(&directory);
    let encoded = run(&["llama", "encode", path(&directory), "ab"]);
    assert_eq!(encoded.status.code(), exited(Success), "{}", text(&encoded.stderr));
    assert_eq!(text(&encoded.stdout), "99 100\n");
    let generated =
        run(&["llama", "generate", path(&directory), "--ids", "99,100", "--tokens", "2"]);
    assert_eq!(generated.status.code(), exited(Success), "{}", text(&generated.stderr));
    let prose = directory.join("prose.tsv");
    std::fs::write(&prose, "licences\tnowhere\t0\t99 100 99 101\n").expect("the prose is written");
    let options = ["--prose", path(&prose), "--configurations", "wide,w8a8", "--threads", "2"];
    let widths = run(&[&["llama", "widths", path(&directory)], &options[..]].concat());
    assert_eq!(widths.status.code(), exited(Success), "{}", text(&widths.stderr));
    let table = text(&widths.stdout);
    assert!(table.contains("| wide |") && table.contains("| w8a8 |"), "{table}");
    let ledger = directory.join("ledger.tsv");
    let options = ["--ids", "99,100", "--generate", "1", "--ledger", path(&ledger)];
    let token = run(&[&["llama", "token", path(&directory)], &options[..]].concat());
    assert_eq!(token.status.code(), exited(Success), "{}", text(&token.stderr));
    assert!(text(&token.stdout).contains("journal: "), "{}", text(&token.stdout));
    assert!(ledger.exists());
    let options =
        ["--prose", path(&prose), "--lengths", "1,3", "--capture", "4", "--parallel", "2"];
    let forms = run(&[&["llama", "forms", path(&directory)], &options[..]].concat());
    assert_eq!(forms.status.code(), exited(Success), "{}", text(&forms.stderr));
    assert!(text(&forms.stdout).contains("products in the form"), "{}", text(&forms.stdout));
}

#[test]
fn continuations_are_written_greedily_and_from_seeds() {
    let directory = scratch("continuations");
    let (checkpoint, tokenizer) = llama2c(&directory);
    let prompts = directory.join("prompts.txt");
    std::fs::write(&prompts, "ab\n---\nba\n").expect("the prompts are written");
    let arguments = [path(&checkpoint), path(&tokenizer), path(&prompts)];
    let options = ["--greedy", "--seeds", "1-2", "--tokens", "3", "--window", "8,2"];
    let written = run(&[&["llama2c", "continuations"], &arguments[..], &options[..]].concat());
    assert_eq!(written.status.code(), exited(Success), "{}", text(&written.stderr));
}

#[test]
fn a_missing_file_exits_with_the_status_of_a_file() {
    let directory = scratch("missing");
    let inspected = run(&["bitnet", "inspect", path(&directory)]);
    assert_eq!(inspected.status.code(), exited(InputOutput));
    assert!(text(&inspected.stderr).contains("config.json"), "{}", text(&inspected.stderr));
}

#[test]
fn a_malformed_file_is_refused_and_a_malformed_flag_is_a_usage_error() {
    let directory = scratch("malformed");
    let (_, tokenizer) = llama2c(&directory);
    let tokenizer = path(&tokenizer);
    let refused = run(&["llama2c", "generate", tokenizer, tokenizer]);
    assert_eq!(refused.status.code(), exited(Refused));
    assert!(text(&refused.stderr).contains("tokenizer.bin"), "{}", text(&refused.stderr));
    let usage = run(&["llama2c", "generate", tokenizer, tokenizer, "--steps", "many"]);
    assert_eq!(usage.status.code(), exited(Usage));
    assert!(text(&usage.stderr).contains("--steps"), "{}", text(&usage.stderr));
    let unknown = run(&["llama2c", "generate", tokenizer, tokenizer, "--step", "4"]);
    assert_eq!(unknown.status.code(), exited(Usage));
}

#[test]
fn a_staged_option_the_run_would_ignore_is_a_usage_error() {
    let staged = ["llama2c", "staged", "nowhere.bin", "nowhere-tokenizer.bin"];
    let refused: [&[&str]; 15] = [
        &["--window", "8,4", "--show", "8x2", "--show-cycles", "1", "--write-program", "p.blc"],
        &["--window", "8,4", "--write-program", "p.blc", "--temperature", "0.5"],
        &["--window", "8,4", "--show", "8x2", "--journal", "check"],
        &["--window", "8,4", "--show", "8x2", "--show-cycles", "1", "--journal", "check"],
        &["--window", "8,4", "--journal", "touched"],
        &["--journal", "touched"],
        &["--window", "8,4", "--pass", "float"],
        &["--window", "8,4", "--ledger", "ledger.txt"],
        &["--window", "8,4", "--timelapse", "frames"],
        &["--show", "8x2"],
        &["--write-program", "p.blc"],
        &["--window", "8,4", "--show-frames", "frames"],
        &["--term-at", "5"],
        &["--chain-limit", "5"],
        &["--seed", "3"],
    ];
    for options in refused {
        let ran = run(&[&staged[..], options].concat());
        assert_eq!(ran.status.code(), exited(Usage), "{options:?}: {}", text(&ran.stderr));
    }
    // What the interleaved display does take reaches the files, and finds
    // none.
    let shown = ["--window", "8,4", "--show", "8x2", "--show-cycles", "1", "--journal", "touched"];
    let ran = run(&[&staged[..], &shown].concat());
    assert_eq!(ran.status.code(), exited(InputOutput), "{}", text(&ran.stderr));
}

#[test]
fn a_llama2c_model_runs_staged_in_either_pass_and_its_journal_checks() {
    let directory = scratch("staged");
    let (checkpoint, tokenizer) = llama2c(&directory);
    let model = [path(&checkpoint), path(&tokenizer)];
    let staged = |options: &[&str]| {
        let ran = run(&[&["llama2c", "staged"], &model[..], &["--prompt", "ab"], options].concat());
        assert_eq!(ran.status.code(), exited(Success), "{options:?}: {}", text(&ran.stderr));
        text(&ran.stdout).to_owned()
    };
    let float = staged(&["--tokens", "2", "--pass", "float", "--journal", "check"]);
    assert!(float.starts_with("ab") && float.contains("positions of the float pass"), "{float}");
    let windowed = staged(&["--tokens", "3", "--window", "6,2", "--journal", "check"]);
    assert!(windowed.contains("The same tokens as the native pass"), "{windowed}");
    assert!(windowed.contains("rebuilt from the journal"), "{windowed}");
    let page = staged(&["--tokens", "2", "--window", "6,2", "--show", "8x2"]);
    assert!(page.contains("the native page of the same text"), "{page}");
    let frames = directory.join("frames");
    let display = ["--show", "8x2", "--show-cycles", "1", "--show-frames", path(&frames)];
    let interleaved = staged(
        &[&["--tokens", "2", "--window", "6,2", "--journal", "touched"], &display[..]].concat(),
    );
    assert!(interleaved.contains("pages made from the journal"), "{interleaved}");
    assert!(frames.join("displays.tsv").exists());
}

#[test]
fn two_files_of_logits_are_compared_and_a_malformed_one_refused() {
    let directory = scratch("compare");
    let (checkpoint, tokenizer) = llama2c(&directory);
    let model = [path(&checkpoint), path(&tokenizer)];
    let logits = |name: &str, prompt: &str| {
        let file = directory.join(name);
        let options = ["--prompt", prompt, "--steps", "4", "--logits", path(&file)];
        let ran = run(&[&["llama2c", "generate"], &model[..], &options].concat());
        assert_eq!(ran.status.code(), exited(Success), "{}", text(&ran.stderr));
        file
    };
    let (first, again, other) =
        (logits("a.lgts", "ab"), logits("b.lgts", "ab"), logits("c.lgts", "ba"));
    let same = run(&["llama2c", "compare", path(&first), path(&again)]);
    assert_eq!(same.status.code(), exited(Success), "{}", text(&same.stderr));
    assert!(text(&same.stdout).contains("fed tokens identical: true"), "{}", text(&same.stdout));
    let differ = run(&["llama2c", "compare", path(&first), path(&other)]);
    assert!(
        text(&differ.stdout).contains("fed tokens identical: false"),
        "{}",
        text(&differ.stdout)
    );
    let malformed = run(&["llama2c", "compare", path(&first), model[1]]);
    assert_eq!(malformed.status.code(), exited(Refused), "{}", text(&malformed.stderr));
}

#[test]
fn a_bitnet_window_option_the_shown_run_would_ignore_is_a_usage_error() {
    let window = ["bitnet", "window", "nowhere", "--prompt", "a"];
    for options in [&["--show", "8x2", "--check"][..], &["--show", "8x2", "--list", "list.txt"]] {
        let ran = run(&[&window[..], options].concat());
        assert_eq!(ran.status.code(), exited(Usage), "{options:?}: {}", text(&ran.stderr));
    }
    let unprompted = run(&["bitnet", "window", "nowhere", "--ids", "1", "--show", "8x2"]);
    assert_eq!(unprompted.status.code(), exited(Usage), "{}", text(&unprompted.stderr));
    assert_eq!(run(&[&window[..], &["--show", "8x2"]].concat()).status.code(), exited(InputOutput));
}
