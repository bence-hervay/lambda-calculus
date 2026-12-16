//! A staged run kept on disk, so that a later process shows it without
//! making it again: its tokens and its [journal](super::journal), under a
//! [`RunKey`] that digests everything the run was made from.
//!
//! A run is a function of its inputs and of the program that ran it: the
//! model's and the tokenizer's bytes, the prompt, the policy and the other
//! choices of the caller, and the library's definitions, the machine and
//! the evaluator, all of which are in the program's executable (the
//! definitions are compiled in). The caller names each input as a part of
//! the key ([`RunKeyBuilder::part`]) and adds the executable
//! ([`RunKeyBuilder::executable`]); a run is found again only under the
//! key it was saved with, so a changed byte of any of them, a rebuilt
//! program included, makes it again. The key is kept in the file as well
//! as in its name, and a file under another key is refused.
//!
//! What is read back is checked as a journal is
//! ([`Journal::from_bytes`]): every place within its table and every value
//! against its digest, so a damaged file is an error and not a wrong
//! run.

mod error;
mod key;
#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};

pub use self::error::SavedRunError;
pub use self::key::{RunKey, RunKeyBuilder};
use super::journal::{Journal, RecordError};
use crate::model::TokenId;

/// How a saved run's file begins.
const MAGIC: &[u8] = b"lambda-calculus saved run\n";

/// The version of the format this writes and reads.
const VERSION: u32 = 1;

/// What a staged run gave that showing it needs: its tokens and its
/// journal.
#[derive(Debug)]
pub struct SavedRun {
    /// The prompt's tokens, the beginning first.
    pub prompt: Vec<TokenId>,
    /// The tokens it put out.
    pub tokens: Vec<TokenId>,
    /// The model's steps it took.
    pub steps: u64,
    /// The journal of every application.
    pub journal: Journal,
}

impl SavedRun {
    /// The run as bytes, under `key`.
    ///
    /// # Errors
    ///
    /// Fails with the journal's failure if it could not record an
    /// application: such a run is not kept.
    pub fn to_bytes(&self, key: RunKey) -> Result<Vec<u8>, RecordError> {
        let journal = self.journal.to_bytes()?;
        let mut bytes = Vec::with_capacity(journal.len() + 64);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&VERSION.to_le_bytes());
        bytes.extend_from_slice(&key.get().to_le_bytes());
        for tokens in [&self.prompt, &self.tokens] {
            let count = u32::try_from(tokens.len()).expect("fewer than 2^32 tokens");
            bytes.extend_from_slice(&count.to_le_bytes());
            for token in tokens {
                bytes.extend_from_slice(&token.get().to_le_bytes());
            }
        }
        bytes.extend_from_slice(&self.steps.to_le_bytes());
        bytes.extend_from_slice(&journal);
        Ok(bytes)
    }

    /// The run saved as `bytes`, if it was saved under `key`.
    ///
    /// # Errors
    ///
    /// Fails if the bytes are not a saved run of this version, if they were
    /// saved under another key, or if its journal cannot be read.
    pub fn from_bytes(bytes: &[u8], key: RunKey) -> Result<Self, SavedRunError> {
        let mut offset = 0;
        let mut take = |length: usize, what: &'static str| {
            let taken = bytes
                .get(offset..offset + length)
                .ok_or(SavedRunError::Truncated { offset: bytes.len(), what })?;
            offset += length;
            Ok::<_, SavedRunError>(taken)
        };
        if take(MAGIC.len(), "the start").ok() != Some(MAGIC) {
            return Err(SavedRunError::NotASavedRun);
        }
        let word = |bytes: &[u8]| u32::from_le_bytes(bytes.try_into().expect("four bytes"));
        let version = word(take(4, "the version")?);
        if version != VERSION {
            return Err(SavedRunError::Version { found: version, read: VERSION });
        }
        let saved = RunKey::new(u128::from_le_bytes(
            take(16, "the key")?.try_into().expect("sixteen bytes"),
        ));
        if saved != key {
            return Err(SavedRunError::OtherRun { saved, asked: key });
        }
        let mut lists = [Vec::new(), Vec::new()];
        for list in &mut lists {
            let count = word(take(4, "a count of tokens")?) as usize;
            let tokens = take(count.saturating_mul(4), "tokens")?;
            list.extend(tokens.chunks_exact(4).map(|token| TokenId::new(word(token))));
        }
        let steps = u64::from_le_bytes(take(8, "the steps")?.try_into().expect("eight bytes"));
        let journal = Journal::from_bytes(&bytes[offset..]).map_err(SavedRunError::Journal)?;
        let [prompt, tokens] = lists;
        Ok(Self { prompt, tokens, steps, journal })
    }

    /// Where a run saved under `key` is kept in `directory`: a file named
    /// by the key.
    #[must_use]
    pub fn path_in(directory: &Path, key: RunKey) -> PathBuf {
        directory.join(format!("run-{key}.saved"))
    }

    /// Keeps the run in `directory` under `key`, and gives the file. The
    /// file is written whole under another name and then renamed, so that
    /// processes saving the same run at once leave one whole file, and a
    /// process stopped while it writes leaves none.
    ///
    /// # Errors
    ///
    /// Fails if the journal is incomplete or the file cannot be written.
    pub fn save(&self, directory: &Path, key: RunKey) -> Result<PathBuf, SavedRunError> {
        let bytes = self.to_bytes(key).map_err(SavedRunError::Incomplete)?;
        let path = Self::path_in(directory, key);
        let part = directory.join(format!("run-{key}.saved.{}.part", std::process::id()));
        let io = |error: std::io::Error| SavedRunError::Io {
            path: path.display().to_string(),
            message: error.to_string(),
        };
        std::fs::create_dir_all(directory).map_err(io)?;
        std::fs::write(&part, bytes).map_err(io)?;
        std::fs::rename(&part, &path).map_err(io)?;
        Ok(path)
    }

    /// The run kept in `directory` under `key`, if there is one.
    ///
    /// # Errors
    ///
    /// Fails if a file is there and cannot be read, or is not the run
    /// saved under `key`.
    pub fn load(directory: &Path, key: RunKey) -> Result<Option<Self>, SavedRunError> {
        let path = Self::path_in(directory, key);
        match std::fs::read(&path) {
            Ok(bytes) => Self::from_bytes(&bytes, key).map(Some),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(SavedRunError::Io {
                path: path.display().to_string(),
                message: error.to_string(),
            }),
        }
    }
}
