//! How large an instance of a workload is.

use std::fmt;

/// The size of a workload: how many iterations a loop makes, which number a
/// function is applied to, how many cases of a suite are run. Each workload
/// says what its size counts in [`Workload::size_unit`](super::Workload).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Size(u64);

impl Size {
    /// The size `value`.
    #[must_use]
    pub const fn new(value: u64) -> Self {
        Self(value)
    }

    /// The size as a number.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for Size {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}
