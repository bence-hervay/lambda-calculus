//! What can be wrong with the files of a sharded checkpoint, against its
//! index.

use std::fmt;

/// Files of a checkpoint that do not hold what its index says they hold.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ShardError {
    /// A file holds a tensor the index does not name.
    NotIndexed {
        /// The tensor.
        tensor: String,
        /// The file that holds it.
        file: String,
    },
    /// A file holds a tensor the index names in another file.
    InAnotherFile {
        /// The tensor.
        tensor: String,
        /// The file that holds it.
        file: String,
        /// The file the index names for it.
        indexed: String,
    },
    /// A tensor the index names is not in the file it names for it.
    NotInItsFile {
        /// The tensor.
        tensor: String,
        /// The file the index names for it.
        file: String,
    },
    /// The bytes of all the tensors together are not what the index
    /// states.
    TotalSize {
        /// The bytes the index states.
        stated: u64,
        /// The bytes the files hold.
        found: u64,
    },
    /// The elements of all the tensors together are not what the index
    /// states.
    TotalParameters {
        /// The elements the index states.
        stated: u64,
        /// The elements the files hold.
        found: u64,
    },
}

impl fmt::Display for ShardError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotIndexed { tensor, file } => {
                write!(
                    formatter,
                    "{file} holds the tensor {tensor:?}, which the index does not name"
                )
            }
            Self::InAnotherFile { tensor, file, indexed } => write!(
                formatter,
                "{file} holds the tensor {tensor:?}, which the index names in {indexed}"
            ),
            Self::NotInItsFile { tensor, file } => {
                write!(formatter, "the index names the tensor {tensor:?} in {file}, which lacks it")
            }
            Self::TotalSize { stated, found } => write!(
                formatter,
                "the index states {stated} bytes of tensors, and the files hold {found}"
            ),
            Self::TotalParameters { stated, found } => write!(
                formatter,
                "the index states {stated} parameters, and the files hold {found}"
            ),
        }
    }
}

impl std::error::Error for ShardError {}
