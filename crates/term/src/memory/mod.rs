//! What the process holds in memory, as Linux reports it in
//! `/proc/self/status`: what the tools and examples print beside a run's
//! costs. A run's costs in beta-steps, instructions and nodes are its
//! returned metrics; memory is the system's, and is read from it. Only
//! Linux has `/proc`: elsewhere [`Resident::read`] says nothing and
//! [`reset_peak`] does nothing.

#[cfg(test)]
mod tests;

/// A count of bytes.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Debug)]
pub struct Bytes(pub u64);

impl Bytes {
    /// The count in gigabytes of a thousand million bytes, for printing.
    #[must_use]
    pub fn gigabytes(self) -> f64 {
        self.0 as f64 / 1e9
    }

    /// The count in megabytes of a million bytes, for printing.
    #[must_use]
    pub fn megabytes(self) -> f64 {
        self.0 as f64 / 1e6
    }

    /// The bytes `self` holds beyond `other`, or none.
    #[must_use]
    pub const fn saturating_sub(self, other: Self) -> Self {
        Self(self.0.saturating_sub(other.0))
    }
}

/// The process's resident memory: what it holds now, and the most it has
/// held since it started or its peak was last set back.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Resident {
    /// What the process holds now.
    pub now: Bytes,
    /// The most it has held.
    pub peak: Bytes,
}

impl Resident {
    /// The process's resident memory, or `None` where the system does not
    /// say (on any system but Linux).
    #[must_use]
    pub fn read() -> Option<Self> {
        Self::parse(&std::fs::read_to_string("/proc/self/status").ok()?)
    }

    /// The resident memory `status`, a `/proc/<pid>/status` file, states,
    /// or `None` if it lacks either line or either is malformed.
    #[must_use]
    pub fn parse(status: &str) -> Option<Self> {
        let field = |name: &str| -> Option<Bytes> {
            let line = status.lines().find(|line| line.starts_with(name))?;
            let mut words = line[name.len()..].split_whitespace();
            let kilobytes: u64 = words.next()?.parse().ok()?;
            if words.next() != Some("kB") || words.next().is_some() {
                return None;
            }
            Some(Bytes(kilobytes.checked_mul(1024)?))
        };
        Some(Self { now: field("VmRSS:")?, peak: field("VmHWM:")? })
    }
}

/// Sets the process's peak resident memory back to what it holds now, so
/// that [`Resident::peak`] measures from here; whether the system allowed
/// it.
pub fn reset_peak() -> bool {
    std::fs::write("/proc/self/clear_refs", "5").is_ok()
}
