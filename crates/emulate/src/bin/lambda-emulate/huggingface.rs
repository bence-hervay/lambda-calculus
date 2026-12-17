//! What a model's directory from Hugging Face holds: its checkpoint, one
//! file or the files an index names, and its tokenizer, read by this
//! crate's own readers, and the tables that print its shape and tensors.

use lambda_emulate::huggingface::tokenizer::{TokenizerFile, read_tokenizer_file};
use lambda_emulate::huggingface::{
    Checkpoint, INDEX_FILE, SINGLE_FILE, ShardIndex, pipeline, read_index,
};
use lambda_emulate::safetensors::{self, Safetensors};
use lambda_emulate::{Constants, Shape, TokenId};
use lambda_library::components::text::pipeline::Pipeline;

use crate::failure::Failure;
use crate::files::read_file;

/// Prints a model's shape, its constants and its special tokens.
pub fn print_shape(
    shape: &Shape,
    constants: Constants,
    beginning: Option<TokenId>,
    ends: &[TokenId],
) {
    println!("shape");
    println!("  width              {}", shape.width());
    println!("  hidden             {}", shape.hidden());
    println!("  layers             {}", shape.layers());
    println!("  heads              {} of width {}", shape.heads(), shape.head_width());
    println!("  key-value heads    {}", shape.key_value_heads());
    println!("  vocabulary         {}", shape.vocabulary());
    println!("  context            {}", shape.context());
    println!("constants");
    println!("  norm epsilon       {:e}", constants.norm_epsilon);
    println!("  rotary base        {}", constants.rotary_base);
    let ends: Vec<String> = ends.iter().map(|token| token.get().to_string()).collect();
    match beginning {
        Some(token) => println!("  beginning token    {}", token.get()),
        None => println!("  beginning token    none"),
    }
    println!("  end tokens         [{}]", ends.join(", "));
}

/// The bytes of a checkpoint's files: `model.safetensors` alone, or the
/// index and the files it names, in its order.
pub struct CheckpointBytes {
    index: Option<ShardIndex>,
    files: Vec<Vec<u8>>,
}

/// Reads the checkpoint's files from `directory`: `model.safetensors` if
/// it is there, and otherwise the index and every file it names.
pub fn read_checkpoint_bytes(directory: &str) -> Result<CheckpointBytes, Failure> {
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
pub fn read_checkpoint(
    bytes: &CheckpointBytes,
) -> Result<(Vec<Safetensors<'_>>, Checkpoint<'_>), Failure> {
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

/// Prints the table of a checkpoint's tensors, the count of its
/// parameters and its files' metadata.
pub fn print_tensors(files: &[Safetensors<'_>], checkpoint: &Checkpoint<'_>) {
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

/// The `tokenizer.json` of `directory`.
pub fn read_tokenizer(directory: &str) -> Result<TokenizerFile, Failure> {
    read_tokenizer_file(&read_file(directory, "tokenizer.json")?)
        .map_err(|error| Failure::from(format!("tokenizer.json: {error}")))
}

/// The library's tokenizer, converted from `tokenizer`.
pub fn build(tokenizer: &TokenizerFile) -> Result<Pipeline, Failure> {
    Ok(pipeline(tokenizer).map_err(|error| format!("tokenizer.json: {error}"))?)
}
