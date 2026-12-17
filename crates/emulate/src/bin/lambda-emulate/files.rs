//! Files every family reads: a file's bytes, ids, and a reference's cases
//! and the scores they hold.

use std::path::Path;

use lambda_emulate::TokenId;

use crate::failure::{Failure, file_failed, refused};

/// The bytes of the file at `path`.
pub fn read(path: &Path) -> Result<Vec<u8>, Failure> {
    std::fs::read(path).map_err(|error| file_failed!("{}: {error}", path.display()))
}

/// The bytes of the file `name` of `directory`.
pub fn read_file(directory: &str, name: &str) -> Result<Vec<u8>, Failure> {
    read(&Path::new(directory).join(name))
}

/// Ids written as numbers between commas or white space.
pub fn parse_ids(text: &str) -> Result<Vec<TokenId>, String> {
    text.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|word| !word.is_empty())
        .map(|word| word.parse().map(TokenId::new).map_err(|_| format!("`{word}` is no id")))
        .collect()
}

/// The two lines of a case's `ids.txt`: the prompt's ids, never none, and
/// the generated ones.
pub fn read_ids(case: &str) -> Result<(Vec<TokenId>, Vec<TokenId>), Failure> {
    let text = String::from_utf8(read_file(case, "ids.txt")?)
        .map_err(|_| refused!("{case}/ids.txt is not UTF-8"))?;
    let mut lines = text.lines();
    let prompt = parse_ids(lines.next().unwrap_or_default())?;
    let generated = parse_ids(lines.next().unwrap_or_default())?;
    if prompt.is_empty() {
        return Err(refused!("{case}/ids.txt has no prompt"));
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
) -> Result<Vec<Vec<f64>>, Failure> {
    let bytes = read_file(case, name)?;
    if bytes.len() != rows * columns * width {
        return Err(refused!(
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
pub fn case_directories(reference: &str) -> Result<Vec<(String, String)>, Failure> {
    let mut names: Vec<String> = std::fs::read_dir(reference)
        .map_err(|error| file_failed!("{reference}: {error}"))?
        .filter_map(|entry| entry.ok()?.file_name().into_string().ok())
        .filter(|name| name.starts_with("case-"))
        .collect();
    names.sort();
    Ok(names.into_iter().map(|name| (format!("{reference}/{name}"), name)).collect())
}
