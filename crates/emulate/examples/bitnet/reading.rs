//! Reading a checkpoint's directory, a reference's cases and the memory
//! the process holds.

use std::time::Instant;

use lambda_emulate::TokenId;
use lambda_emulate::bitnet::BitNetModel;
use lambda_emulate::huggingface::bitnet::{self, BitNetConfig, BitNetTensors};
use lambda_emulate::huggingface::tokenizer::read_tokenizer_file;
use lambda_emulate::huggingface::{
    Checkpoint, INDEX_FILE, SINGLE_FILE, ShardIndex, pipeline, read_index,
};
use lambda_emulate::safetensors::{self, Safetensors};
use lambda_library::components::text::pipeline::Pipeline;

/// Reads the file `name` of `directory`.
pub fn read_file(directory: &str, name: &str) -> Result<Vec<u8>, String> {
    let path = format!("{directory}/{name}");
    std::fs::read(&path).map_err(|error| format!("{path}: {error}"))
}

/// The bytes of a checkpoint's files: `model.safetensors` alone, or the
/// index and the files it names, in its order.
struct CheckpointBytes {
    index: Option<ShardIndex>,
    files: Vec<Vec<u8>>,
}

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

/// The configuration of the model of `directory`.
pub fn read_config(directory: &str) -> Result<BitNetConfig, String> {
    bitnet::read_config(&read_file(directory, "config.json")?)
        .map_err(|error| format!("config.json: {error}"))
}

/// The library's tokenizer, converted from the `tokenizer.json` of
/// `directory`.
pub fn read_pipeline(directory: &str) -> Result<Pipeline, String> {
    let file = read_tokenizer_file(&read_file(directory, "tokenizer.json")?)
        .map_err(|error| format!("{directory}/tokenizer.json: {error}"))?;
    pipeline(&file).map_err(|error| format!("{directory}/tokenizer.json: {error}"))
}

/// The tokens of `text` by `pipeline`, refused if there are none.
pub fn encode(pipeline: &Pipeline, text: &str) -> Result<Vec<TokenId>, String> {
    let tokens = pipeline.encode(text);
    if tokens.is_empty() {
        return Err(format!("`{text}` has no tokens"));
    }
    Ok(tokens)
}

/// The tokens of a case's `prompt.txt`, without the line's end the file
/// closes with.
pub fn read_prompt(case: &str, pipeline: &Pipeline) -> Result<Vec<TokenId>, String> {
    let text = String::from_utf8(read_file(case, "prompt.txt")?)
        .map_err(|_| format!("{case}/prompt.txt is not UTF-8"))?;
    encode(pipeline, text.strip_suffix('\n').unwrap_or(&text))
}

/// Reads the model of `directory` and hands it to `work`.
pub fn with_model<T>(
    directory: &str,
    work: impl FnOnce(&BitNetModel<'_>) -> Result<T, String>,
) -> Result<T, String> {
    let started = Instant::now();
    let config = read_config(directory)?;
    let bytes = read_checkpoint_bytes(directory)?;
    let (_files, checkpoint) = read_checkpoint(&bytes)?;
    let tensors = BitNetTensors::new(&config, &checkpoint).map_err(|error| error.to_string())?;
    let model = BitNetModel::new(&config, &tensors).map_err(|error| error.to_string())?;
    let resident = memory().map_or(0, |(_, resident)| resident);
    eprintln!(
        "read {directory} in {:.2?}; {:.2} GB resident",
        started.elapsed(),
        gigabytes(resident)
    );
    work(&model)
}

/// Ids written as numbers between white space.
pub fn parse_ids(text: &str) -> Result<Vec<TokenId>, String> {
    text.split_whitespace()
        .map(|word| word.parse().map(TokenId::new).map_err(|_| format!("`{word}` is no id")))
        .collect()
}

/// The two lines of a case's `ids.txt`: the prompt's ids and the ids
/// generated after it, neither empty.
pub fn read_ids(case: &str) -> Result<(Vec<TokenId>, Vec<TokenId>), String> {
    let text = String::from_utf8(read_file(case, "ids.txt")?)
        .map_err(|_| format!("{case}/ids.txt is not UTF-8"))?;
    let mut lines = text.lines();
    let prompt = parse_ids(lines.next().unwrap_or_default())?;
    let generated = parse_ids(lines.next().unwrap_or_default())?;
    if prompt.is_empty() || generated.is_empty() {
        return Err(format!("{case}/ids.txt needs a prompt and generated ids"));
    }
    Ok((prompt, generated))
}

/// The names of the `case-*` directories of `reference`, sorted, only
/// those of `chosen` if it is given.
pub fn case_names(reference: &str, chosen: Option<&[String]>) -> Result<Vec<String>, String> {
    let mut names: Vec<String> = std::fs::read_dir(reference)
        .map_err(|error| format!("{reference}: {error}"))?
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| name.starts_with("case-"))
        .filter(|name| chosen.is_none_or(|chosen| chosen.contains(name)))
        .collect();
    names.sort();
    Ok(names)
}

/// `rows` rows of `columns` little-endian binary64 numbers.
pub fn read_rows(
    case: &str,
    name: &str,
    rows: usize,
    columns: usize,
) -> Result<Vec<Vec<f64>>, String> {
    let bytes = read_file(case, name)?;
    if bytes.len() != rows * columns * 8 {
        return Err(format!("{case}/{name} has {} bytes, not {rows} × {columns} × 8", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(columns * 8)
        .map(|row| {
            row.chunks_exact(8)
                .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap_or_default()))
                .collect()
        })
        .collect())
}

/// The peak and current resident memory of the process, in bytes, where
/// the system says.
pub fn memory() -> Option<(u64, u64)> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let field = |name: &str| -> Option<u64> {
        let line = status.lines().find(|line| line.starts_with(name))?;
        let kilobytes: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kilobytes * 1024)
    };
    Some((field("VmHWM:")?, field("VmRSS:")?))
}

/// `bytes` in gigabytes, for printing.
pub fn gigabytes(bytes: u64) -> f64 {
    bytes as f64 / 1e9
}
