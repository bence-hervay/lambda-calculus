//! Inspects a model released on Hugging Face from its directory: the
//! shape and constants its `config.json` gives, the table of the tensors
//! of its checkpoint with their types and sizes, the number of
//! parameters, and what its `tokenizer.json` holds and converts to.
//!
//! The checkpoint is `model.safetensors` if the directory has it, and
//! otherwise the files `model.safetensors.index.json` names, checked
//! against the index.
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example huggingface -- inspect SmolLM2-135M
//! ```
//!
//! With `--float`, the weights are also read into a `FloatModel`, every
//! one converted to `f32`, which takes four bytes a parameter.
//!
//! `encode` builds the library's tokenizer from the directory's
//! `tokenizer.json` alone and writes the tokens of a text on one line:
//!
//! ```sh
//! cargo run --release -p lambda-emulate --example huggingface -- encode SmolLM2-135M 'The capital of France is'
//! ```
//!
//! The files are read by this crate's own readers; nothing in the
//! directory is executed.

use std::process::ExitCode;
use std::time::Instant;

use lambda_emulate::huggingface::tokenizer::{TokenizerFile, read_tokenizer_file};
use lambda_emulate::huggingface::{
    Checkpoint, INDEX_FILE, LlamaConfig, LlamaTensors, SINGLE_FILE, ShardIndex, pipeline,
    read_config, read_index, tokenizer_parts,
};
use lambda_emulate::safetensors::{self, Safetensors};
use lambda_library::components::text::pipeline::Pipeline;

/// Reads the file `name` of `directory`.
fn read_file(directory: &str, name: &str) -> Result<Vec<u8>, String> {
    let path = format!("{directory}/{name}");
    std::fs::read(&path).map_err(|error| format!("{path}: {error}"))
}

fn print_config(config: &LlamaConfig) {
    let shape = &config.shape;
    println!("shape");
    println!("  width              {}", shape.width());
    println!("  hidden             {}", shape.hidden());
    println!("  layers             {}", shape.layers());
    println!("  heads              {} of width {}", shape.heads(), shape.head_width());
    println!("  key-value heads    {}", shape.key_value_heads());
    println!("  vocabulary         {}", shape.vocabulary());
    println!("  context            {}", shape.context());
    println!("constants");
    println!("  norm epsilon       {:e}", config.constants.norm_epsilon);
    println!("  rotary base        {}", config.constants.rotary_base);
    println!("  tied embeddings    {}", config.tied_embeddings);
    let ends: Vec<String> = config.ends.iter().map(|token| token.get().to_string()).collect();
    match config.beginning {
        Some(token) => println!("  beginning token    {}", token.get()),
        None => println!("  beginning token    none"),
    }
    println!("  end tokens         [{}]", ends.join(", "));
}

/// The bytes of a checkpoint's files: `model.safetensors` alone, or the
/// index and the files it names, in its order.
struct CheckpointBytes {
    index: Option<ShardIndex>,
    files: Vec<Vec<u8>>,
}

/// Reads the checkpoint's files from `directory`: `model.safetensors` if
/// it is there, and otherwise the index and every file it names.
fn read_checkpoint_bytes(directory: &str) -> Result<CheckpointBytes, String> {
    if std::path::Path::new(&format!("{directory}/{SINGLE_FILE}")).exists() {
        return Ok(CheckpointBytes {
            index: None,
            files: vec![read_file(directory, SINGLE_FILE)?],
        });
    }
    let index = read_index(&read_file(directory, INDEX_FILE)?)
        .map_err(|error| format!("{INDEX_FILE}: {error}"))?;
    let files =
        index.files().iter().map(|name| read_file(directory, name)).collect::<Result<_, _>>()?;
    Ok(CheckpointBytes { index: Some(index), files })
}

/// The safetensors files of `bytes`, and the checkpoint they make.
fn read_checkpoint(
    bytes: &CheckpointBytes,
) -> Result<(Vec<Safetensors<'_>>, Checkpoint<'_>), String> {
    let names: Vec<&str> = match &bytes.index {
        Some(index) => index.files().iter().map(String::as_str).collect(),
        None => vec![SINGLE_FILE],
    };
    let files = bytes
        .files
        .iter()
        .zip(&names)
        .map(|(file, name)| safetensors::read(file).map_err(|error| format!("{name}: {error}")))
        .collect::<Result<Vec<_>, _>>()?;
    let checkpoint = match &bytes.index {
        Some(index) => Checkpoint::sharded(index, &files).map_err(|error| error.to_string())?,
        None => Checkpoint::single(&files[0]),
    };
    Ok((files, checkpoint))
}

fn print_tensors(files: &[Safetensors<'_>], checkpoint: &Checkpoint<'_>) {
    let count = checkpoint.tensors().count();
    println!("tensors ({count}, in the order of their files and their bytes)");
    let width = checkpoint.tensors().map(|(_, tensor)| tensor.name().len()).max().unwrap_or(0);
    let sharded = checkpoint.files().len() > 1;
    println!(
        "  {:<width$}  {:<5}  {:<14}  {:>12}  {:>12}{}",
        "name",
        "type",
        "shape",
        "elements",
        "bytes",
        if sharded { "  file" } else { "" }
    );
    let mut parameters = 0_usize;
    let mut bytes = 0_usize;
    for (file, tensor) in checkpoint.tensors() {
        let shape: Vec<String> = tensor.shape().iter().map(usize::to_string).collect();
        println!(
            "  {:<width$}  {:<5}  {:<14}  {:>12}  {:>12}{}",
            tensor.name(),
            tensor.dtype().name(),
            shape.join(" × "),
            tensor.elements(),
            tensor.bytes().len(),
            if sharded { format!("  {file}") } else { String::new() }
        );
        parameters += tensor.elements();
        bytes += tensor.bytes().len();
    }
    println!("parameters {parameters} in {bytes} bytes of tensors");
    for (file, name) in files.iter().zip(checkpoint.files()) {
        for (key, value) in file.metadata() {
            println!("metadata of {name}: {key} = {value}");
        }
    }
}

fn inspect(directory: &str, float: bool) -> Result<(), String> {
    let config =
        read_config(&read_file(directory, "config.json")?).map_err(|error| error.to_string())?;
    print_config(&config);
    let bytes = read_checkpoint_bytes(directory)?;
    let (files, checkpoint) = read_checkpoint(&bytes)?;
    if checkpoint.files().len() > 1 {
        println!("checkpoint of {} files, each holding what the index says", files.len());
    }
    print_tensors(&files, &checkpoint);
    let tensors = LlamaTensors::new(&config, &checkpoint).map_err(|error| error.to_string())?;
    println!("every tensor is a weight of the model, and every weight a tensor of the checkpoint");
    if float {
        let started = Instant::now();
        let model = tensors.float_model(&config).map_err(|error| error.to_string())?;
        let weights = model.weights();
        let layer_entries: usize = weights
            .layers
            .iter()
            .map(|layer| {
                layer.attention_norm.len()
                    + layer.feed_forward_norm.len()
                    + [
                        &layer.query,
                        &layer.key,
                        &layer.value,
                        &layer.output,
                        &layer.gate,
                        &layer.up,
                        &layer.down,
                    ]
                    .iter()
                    .map(|matrix| matrix.entries().len())
                    .sum::<usize>()
            })
            .sum();
        let entries = weights.embedding.entries().len() + layer_entries + weights.final_norm.len();
        println!("read into a FloatModel: {entries} weights of f32 in {:.2?}", started.elapsed());
    }
    let tokenizer = read_tokenizer(directory)?;
    println!("tokenizer");
    println!("  vocabulary         {} tokens", tokenizer.model.vocabulary.len());
    println!("  merges             {}", tokenizer.model.merges.len());
    println!("  added tokens       {}", tokenizer.added_tokens.len());
    println!("  normalizers        {:?}", tokenizer.normalizers);
    println!("  pre-tokenizers     {:?}", tokenizer.pre_tokenizers);
    println!("  post-processors    {:?}", tokenizer.post_processors);
    println!("  decoders           {:?}", tokenizer.decoders);
    let parts = tokenizer_parts(&tokenizer).map_err(|error| format!("tokenizer.json: {error}"))?;
    println!("converted for the library, the byte-level alphabet undone");
    println!("  tokens             {}", parts.tokens.len());
    println!(
        "  merges             {}, each token made by one merge after its parts",
        parts.merges.len()
    );
    println!("  splits             {:?}", parts.split);
    println!("  special tokens     {}", parts.special.len());
    println!("  shortcut           {}", parts.shortcut);
    let built = build(&tokenizer)?;
    let vocabulary = built.vocabulary();
    let agree = tokenizer
        .model
        .merges
        .iter()
        .all(|merge| vocabulary.pair(merge.left, merge.right) == Some(merge.merged));
    println!(
        "built into the library's tokenizer: {} pairs, {}",
        vocabulary.pair_count(),
        if agree && vocabulary.pair_count() == tokenizer.model.merges.len() {
            "each making the token the file names"
        } else {
            "NOT the tokens the file names"
        }
    );
    Ok(())
}

fn read_tokenizer(directory: &str) -> Result<TokenizerFile, String> {
    read_tokenizer_file(&read_file(directory, "tokenizer.json")?)
        .map_err(|error| format!("tokenizer.json: {error}"))
}

fn build(tokenizer: &TokenizerFile) -> Result<Pipeline, String> {
    pipeline(tokenizer).map_err(|error| format!("tokenizer.json: {error}"))
}

/// Writes the tokens of `text`, by the tokenizer of `directory`, on one
/// line.
fn encode(directory: &str, text: &str) -> Result<(), String> {
    let tokens = build(&read_tokenizer(directory)?)?.encode(text);
    let numbers: Vec<String> = tokens.iter().map(|token| token.get().to_string()).collect();
    println!("{}", numbers.join(" "));
    Ok(())
}

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let result = match arguments.as_slice() {
        [command, directory] if command == "inspect" => inspect(directory, false),
        [command, directory, flag] if command == "inspect" && flag == "--float" => {
            inspect(directory, true)
        }
        [command, directory, text] if command == "encode" => encode(directory, text),
        _ => Err("inspect DIRECTORY [--float] | encode DIRECTORY TEXT".to_owned()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}
