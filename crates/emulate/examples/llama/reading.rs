//! Reading a model's directory, ids, a reference's cases and prose.

use std::time::Instant;

use lambda_emulate::huggingface::tokenizer::read_tokenizer_file;
use lambda_emulate::huggingface::{Checkpoint, LlamaTensors, read_config, tokenizer_parts};
use lambda_emulate::{FloatModel, TokenId, safetensors};

/// Reads the file `name` of `directory`.
pub fn read_file(directory: &str, name: &str) -> Result<Vec<u8>, String> {
    let path = format!("{directory}/{name}");
    std::fs::read(&path).map_err(|error| format!("{path}: {error}"))
}

/// The model of `directory`, and each token's bytes.
pub fn read_model(directory: &str) -> Result<(FloatModel, Vec<Vec<u8>>), String> {
    let started = Instant::now();
    let config =
        read_config(&read_file(directory, "config.json")?).map_err(|error| error.to_string())?;
    let bytes = read_file(directory, "model.safetensors")?;
    let file = safetensors::read(&bytes).map_err(|error| format!("model.safetensors: {error}"))?;
    let tensors = LlamaTensors::new(&config, &Checkpoint::single(&file))
        .map_err(|error| format!("model.safetensors: {error}"))?;
    let model =
        tensors.float_model(&config).map_err(|error| format!("model.safetensors: {error}"))?;
    let tokenizer = read_tokenizer_file(&read_file(directory, "tokenizer.json")?)
        .map_err(|error| format!("tokenizer.json: {error}"))?;
    let parts = tokenizer_parts(&tokenizer).map_err(|error| format!("tokenizer.json: {error}"))?;
    eprintln!("read {directory} in {:.2?}", started.elapsed());
    Ok((model, parts.tokens))
}

/// Ids written as numbers between commas or white space.
pub fn parse_ids(text: &str) -> Result<Vec<TokenId>, String> {
    text.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|word| !word.is_empty())
        .map(|word| word.parse().map(TokenId::new).map_err(|_| format!("`{word}` is no id")))
        .collect()
}

/// The two lines of a case's `ids.txt`: the prompt's ids and the
/// generated ones.
pub fn read_ids(case: &str) -> Result<(Vec<TokenId>, Vec<TokenId>), String> {
    let text = String::from_utf8(read_file(case, "ids.txt")?)
        .map_err(|_| format!("{case}/ids.txt is not UTF-8"))?;
    let mut lines = text.lines();
    let prompt = parse_ids(lines.next().unwrap_or_default())?;
    let generated = parse_ids(lines.next().unwrap_or_default())?;
    if prompt.is_empty() {
        return Err(format!("{case}/ids.txt has no prompt"));
    }
    Ok((prompt, generated))
}

/// Rows of `columns` numbers of `width` bytes each, little-endian.
pub fn read_rows(
    case: &str,
    name: &str,
    columns: usize,
    rows: usize,
    width: usize,
) -> Result<Vec<Vec<f64>>, String> {
    let bytes = read_file(case, name)?;
    if bytes.len() != rows * columns * width {
        return Err(format!(
            "{case}/{name} has {} bytes, not {rows} × {columns} × {width}",
            bytes.len()
        ));
    }
    let number = |chunk: &[u8]| match width {
        4 => f64::from(f32::from_le_bytes(chunk.try_into().unwrap_or_default())),
        _ => f64::from_le_bytes(chunk.try_into().unwrap_or_default()),
    };
    Ok(bytes
        .chunks_exact(columns * width)
        .map(|row| row.chunks_exact(width).map(number).collect())
        .collect())
}

/// The paths of the `case-*` directories of `reference`, by name.
pub fn case_directories(reference: &str) -> Result<Vec<(String, String)>, String> {
    let mut names: Vec<String> = std::fs::read_dir(reference)
        .map_err(|error| format!("{reference}: {error}"))?
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| name.starts_with("case-"))
        .collect();
    names.sort();
    Ok(names.into_iter().map(|name| (format!("{reference}/{name}"), name)).collect())
}

/// A window of prose: what kind of text it is, and its ids.
pub struct Prose {
    pub category: String,
    pub ids: Vec<TokenId>,
}

/// The windows of a prose file: one a line, its category, origin and
/// character offset, then its ids, separated by tabs.
pub fn read_prose(path: &str) -> Result<Vec<Prose>, String> {
    let text = std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(number, line)| {
            let fields: Vec<&str> = line.split('\t').collect();
            let [category, _, _, ids] = fields.as_slice() else {
                return Err(format!("{path}:{}: not four fields", number + 1));
            };
            let ids = parse_ids(ids).map_err(|error| format!("{path}:{}: {error}", number + 1))?;
            if ids.is_empty() {
                return Err(format!("{path}:{}: no ids", number + 1));
            }
            Ok(Prose { category: (*category).to_owned(), ids })
        })
        .collect()
}
