//! A journal kept on disk: written as bytes once its run has finished,
//! and read back as the journal it was, so that the run need not be made
//! again to show it.
//!
//! The bytes are the journal's tables in order, every number in as few
//! bytes of seven bits as it takes, the lowest first (unsigned LEB128),
//! every string and byte string after its length, a digest in sixteen
//! bytes, a tag a byte. They begin with a line that names the format and
//! a version, and a reader of one version reads no other.
//!
//! Reading checks what the journal's accessors and its
//! [`Unpacker`](super::Unpacker) take on trust: every place within the
//! table it refers into, an entry's parent and the results it reads
//! before it, the shown entries in order, a packed list's words as many
//! as its numbers take, and every value kept as a term decoded and found
//! to have its digest. Bytes that fail any of it are refused with the
//! place they fail at ([`JournalFileError`]), and nothing panics on them.
//!
//! A journal names components and the definitions that prepared values by
//! names that are `&'static str`, as the library's components give them.
//! A name read back is made one by keeping it for the rest of the
//! process, once whatever the number of journals that name it: a few
//! hundred bytes for a run's components.

mod bytes;
mod error;
mod read;
#[cfg(test)]
mod tests;
mod write;

use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

pub use self::error::JournalFileError;
use super::{Journal, RecordError};

/// How a journal file begins.
const MAGIC: &[u8] = b"lambda-calculus journal\n";

/// The version of the format this writes and reads.
const VERSION: u64 = 1;

impl Journal {
    /// The journal as bytes, which [`from_bytes`](Self::from_bytes) reads
    /// back as the journal it is.
    ///
    /// # Errors
    ///
    /// Fails with the journal's [`failure`](Self::failure) if it has one:
    /// a journal that could not record an application is not complete,
    /// and is not kept.
    pub fn to_bytes(&self) -> Result<Vec<u8>, RecordError> {
        match &self.failure {
            Some(failure) => Err(failure.clone()),
            None => Ok(write::write(self)),
        }
    }

    /// The journal written as `bytes` by [`to_bytes`](Self::to_bytes).
    ///
    /// # Errors
    ///
    /// Fails, with where, if the bytes are not a journal of this version
    /// of the format or are not one in full: truncated, malformed, a place
    /// outside its table, a value that is not the term of its digest.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, JournalFileError> {
        read::read(bytes)
    }
}

/// `name`, kept for the rest of the process the first time it is met.
fn interned(name: &str) -> &'static str {
    static NAMES: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    let mut names = NAMES.get_or_init(Mutex::default).lock().unwrap_or_else(|poisoned| {
        // A set of names that only grows is whole whatever panicked while
        // it was held.
        poisoned.into_inner()
    });
    if let Some(&kept) = names.get(name) {
        return kept;
    }
    let kept: &'static str = Box::leak(name.to_owned().into_boxed_str());
    names.insert(kept);
    kept
}
