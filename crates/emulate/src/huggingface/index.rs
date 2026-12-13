//! The index of a checkpoint split into several safetensors files:
//! `model.safetensors.index.json`, which names the file each tensor is in.

use super::fields::{self, Fields};
use super::index_error::IndexError;
use crate::json::{self, Kind, ParseOptions};

/// The file a checkpoint of one safetensors file is in.
pub const SINGLE_FILE: &str = "model.safetensors";

/// The file that indexes a checkpoint split into several.
pub const INDEX_FILE: &str = "model.safetensors.index.json";

/// The index of a sharded checkpoint: the files it is split into and the
/// file of every tensor, with the totals the index states.
///
/// Every file named is a plain name of a `.safetensors` file in the same
/// directory as the index, never a path; the files are numbered in the
/// order the index first names them.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ShardIndex {
    total_size: u64,
    total_parameters: Option<u64>,
    files: Vec<String>,
    /// Every tensor's name and the number of its file, sorted by name.
    tensors: Vec<(String, usize)>,
}

impl ShardIndex {
    /// The bytes of all the tensors together, as the index states them.
    #[must_use]
    pub const fn total_size(&self) -> u64 {
        self.total_size
    }

    /// The elements of all the tensors together, if the index states them.
    #[must_use]
    pub const fn total_parameters(&self) -> Option<u64> {
        self.total_parameters
    }

    /// The files, in the order the index first names them.
    #[must_use]
    pub fn files(&self) -> &[String] {
        &self.files
    }

    /// The number of the file `tensor` is in, among [`files`](Self::files),
    /// if the index names it.
    #[must_use]
    pub fn file_of(&self, tensor: &str) -> Option<usize> {
        let position = self.tensors.binary_search_by(|(name, _)| name.as_str().cmp(tensor)).ok()?;
        Some(self.tensors[position].1)
    }

    /// Every tensor the index names and the number of its file, sorted by
    /// name.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, usize)> {
        self.tensors.iter().map(|(name, file)| (name.as_str(), *file))
    }
}

/// Reads the index of a sharded checkpoint from the text of
/// `model.safetensors.index.json`.
///
/// # Errors
///
/// Fails if the text is not JSON, if a field is missing, unknown or of the
/// wrong kind, or if a file it names is not a plain name of a
/// `.safetensors` file.
pub fn read_index(text: &[u8]) -> Result<ShardIndex, IndexError> {
    read_index_with(text, ParseOptions::default())
}

/// [`read_index`] with the JSON reader's limits given.
///
/// # Errors
///
/// Fails where [`read_index`] does, and where the JSON reader's limits are
/// passed.
pub fn read_index_with(text: &[u8], options: ParseOptions) -> Result<ShardIndex, IndexError> {
    let value = json::parse_with(text, options)?;
    let mut top = Fields::new("", &value)?;
    let mut metadata = Fields::new("metadata", top.required("metadata")?)?;
    let total_size = metadata.count("total_size")? as u64;
    let total_parameters = match metadata.present("total_parameters") {
        Some(value) => Some(fields::count("metadata.total_parameters", value)? as u64),
        None => None,
    };
    metadata.finish()?;
    let map = top.required("weight_map")?;
    top.finish()?;
    let object =
        map.as_object().ok_or_else(|| fields::wrong_kind("weight_map", map, Kind::Object))?;
    let mut files: Vec<String> = Vec::new();
    let mut tensors = Vec::with_capacity(object.len());
    for member in object.members() {
        let file = fields::string(&fields::join("weight_map", &member.key), &member.value)?;
        if !is_plain_file_name(file) {
            return Err(IndexError::FileName {
                offset: member.value.offset,
                name: file.to_owned(),
            });
        }
        let number = match files.iter().position(|known| known == file) {
            Some(number) => number,
            None => {
                files.push(file.to_owned());
                files.len() - 1
            }
        };
        tensors.push((member.key.clone(), number));
    }
    // The JSON reader refuses a key twice, so the names are distinct.
    tensors.sort_unstable();
    Ok(ShardIndex { total_size, total_parameters, files, tensors })
}

/// Whether `name` names a `.safetensors` file in the index's own directory:
/// not empty, no separator of directories, not hidden, and no other
/// character a file system might take for something else.
fn is_plain_file_name(name: &str) -> bool {
    name.len() > ".safetensors".len()
        && name.ends_with(".safetensors")
        && !name.starts_with('.')
        && !name
            .chars()
            .any(|character| matches!(character, '/' | '\\' | ':') || character.is_control())
}
