//! The key a run is saved under: a digest of everything it was made from.

use std::fmt;
use std::hash::{DefaultHasher, Hasher};

/// A digest of everything a run was made from, 128 bits: what a saved run
/// is found by.
///
/// It guards against accident, as a term's digest does: two different
/// sets of inputs share a key with the chance that two random 128-bit
/// numbers are equal. It is made with the standard library's hasher,
/// whose function may change from one release of Rust to the next; a
/// program built with another release digests its own executable anyway,
/// so its runs are under other keys whatever the function.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RunKey(u128);

impl RunKey {
    /// The key whose digest is `digest`: one read back from a file.
    #[must_use]
    pub const fn new(digest: u128) -> Self {
        Self(digest)
    }

    /// The digest.
    #[must_use]
    pub const fn get(self) -> u128 {
        self.0
    }

    /// A key made of parts, each named, in order.
    #[must_use]
    pub fn builder() -> RunKeyBuilder {
        let mut second = DefaultHasher::new();
        second.write(b"the second half");
        RunKeyBuilder { first: DefaultHasher::new(), second }
    }
}

/// The key as 32 hexadecimal digits.
impl fmt::Display for RunKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:032x}", self.0)
    }
}

/// A [`RunKey`] being made: the parts of a run's inputs, each named, in
/// order. Each part enters with its name and both lengths, so that no two
/// different lists of parts are one message.
#[derive(Clone, Debug)]
pub struct RunKeyBuilder {
    first: DefaultHasher,
    second: DefaultHasher,
}

impl RunKeyBuilder {
    /// The part named `name`, whose bytes are `bytes`, added.
    #[must_use]
    pub fn part(mut self, name: &str, bytes: &[u8]) -> Self {
        for hasher in [&mut self.first, &mut self.second] {
            hasher.write_u64(name.len() as u64);
            hasher.write(name.as_bytes());
            hasher.write_u64(bytes.len() as u64);
            hasher.write(bytes);
        }
        self
    }

    /// The executable of this process added as the part `executable`:
    /// the library's definitions, the machine and everything else that
    /// made the run, which a rebuilt program changes.
    ///
    /// # Errors
    ///
    /// Fails if the executable cannot be found or read.
    pub fn executable(self) -> std::io::Result<Self> {
        let bytes = std::fs::read(std::env::current_exe()?)?;
        Ok(self.part("executable", &bytes))
    }

    /// The key.
    #[must_use]
    pub fn finish(self) -> RunKey {
        RunKey((u128::from(self.second.finish()) << 64) | u128::from(self.first.finish()))
    }
}
