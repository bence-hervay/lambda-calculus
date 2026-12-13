//! The tensors of a checkpoint, from one safetensors file or from the
//! files an index splits it into.

use super::index::{SINGLE_FILE, ShardIndex};
use super::shard_error::ShardError;
use crate::safetensors::{Safetensors, TensorView};

/// A tensor of a checkpoint and the number of the file it is in.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Located<'a> {
    file: usize,
    view: TensorView<'a>,
}

/// The tensors of a checkpoint, each a view of the bytes of its file and
/// found by name whichever file it is in.
///
/// A checkpoint of one file is [`single`](Self::single); one split into
/// several by an index is [`sharded`](Self::sharded), which checks the
/// files against the index: every tensor in the file the index names for
/// it, and no other.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Checkpoint<'a> {
    files: Vec<String>,
    /// In the order of the files and, within a file, of their bytes.
    tensors: Vec<Located<'a>>,
    /// Positions in `tensors`, in the order of the tensors' names.
    by_name: Vec<usize>,
}

impl<'a> Checkpoint<'a> {
    /// The checkpoint of one file, `model.safetensors`.
    #[must_use]
    pub fn single(file: &Safetensors<'a>) -> Self {
        let tensors =
            file.tensors().iter().map(|view| Located { file: 0, view: view.clone() }).collect();
        Self::new(vec![SINGLE_FILE.to_owned()], tensors)
    }

    /// The checkpoint `index` splits into `files`, the files the index
    /// names, read in the order of [`ShardIndex::files`].
    ///
    /// # Errors
    ///
    /// Fails if a file holds a tensor the index does not name, or names in
    /// another file; if a tensor the index names is not in its file; or if
    /// the bytes or the elements of all the tensors together are not what
    /// the index states.
    ///
    /// # Panics
    ///
    /// Panics if `files` are not as many as the index names.
    pub fn sharded(index: &ShardIndex, files: &[Safetensors<'a>]) -> Result<Self, ShardError> {
        assert_eq!(files.len(), index.files().len(), "one file for each the index names");
        let name = |number: usize| index.files()[number].clone();
        let mut tensors = Vec::new();
        for (number, file) in files.iter().enumerate() {
            for view in file.tensors() {
                match index.file_of(view.name()) {
                    Some(indexed) if indexed == number => {}
                    Some(indexed) => {
                        return Err(ShardError::InAnotherFile {
                            tensor: view.name().to_owned(),
                            file: name(number),
                            indexed: name(indexed),
                        });
                    }
                    None => {
                        return Err(ShardError::NotIndexed {
                            tensor: view.name().to_owned(),
                            file: name(number),
                        });
                    }
                }
                tensors.push(Located { file: number, view: view.clone() });
            }
        }
        for (tensor, number) in index.tensors() {
            if files[number].get(tensor).is_none() {
                return Err(ShardError::NotInItsFile {
                    tensor: tensor.to_owned(),
                    file: name(number),
                });
            }
        }
        let size: u64 = tensors.iter().map(|located| located.view.bytes().len() as u64).sum();
        if size != index.total_size() {
            return Err(ShardError::TotalSize { stated: index.total_size(), found: size });
        }
        if let Some(stated) = index.total_parameters() {
            let found: u64 = tensors.iter().map(|located| located.view.elements() as u64).sum();
            if found != stated {
                return Err(ShardError::TotalParameters { stated, found });
            }
        }
        Ok(Self::new(index.files().to_vec(), tensors))
    }

    fn new(files: Vec<String>, tensors: Vec<Located<'a>>) -> Self {
        let mut by_name: Vec<usize> = (0..tensors.len()).collect();
        by_name.sort_unstable_by(|&left, &right| {
            tensors[left].view.name().cmp(tensors[right].view.name())
        });
        Self { files, tensors, by_name }
    }

    /// The files, `model.safetensors` alone for a checkpoint of one.
    #[must_use]
    pub fn files(&self) -> &[String] {
        &self.files
    }

    /// The position in `tensors` of the tensor named `name`.
    fn position(&self, name: &str) -> Option<usize> {
        let found =
            self.by_name.binary_search_by(|&index| self.tensors[index].view.name().cmp(name));
        found.ok().map(|position| self.by_name[position])
    }

    /// The tensor named `name`, if there is one, and the number of its
    /// file among [`files`](Self::files).
    pub(super) fn located(&self, name: &str) -> Option<(usize, &TensorView<'a>)> {
        self.position(name).map(|position| {
            let located = &self.tensors[position];
            (located.file, &located.view)
        })
    }

    /// The tensor named `name`, if there is one.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&TensorView<'a>> {
        self.position(name).map(|position| &self.tensors[position].view)
    }

    /// The file the tensor named `name` is in, if there is one.
    #[must_use]
    pub fn file_of(&self, name: &str) -> Option<&str> {
        self.position(name).map(|position| self.files[self.tensors[position].file].as_str())
    }

    /// Every tensor and the file it is in, in the order of the files and,
    /// within a file, of their bytes.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, &TensorView<'a>)> {
        self.tensors.iter().map(|located| (self.files[located.file].as_str(), &located.view))
    }
}
