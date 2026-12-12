//! Whether the machine keeps its memory from one run to the next.

use std::fmt;
use std::str::FromStr;

/// What the machine's memory is at the start of a run of a workload.
///
/// A [`Normalizer`](lambda_reduce::Normalizer) keeps the memory of its
/// runs for the next, and a program that normalises many terms, such as a
/// model run a block at a time, makes one and uses it throughout. A run
/// made with it allocates in pages the process already has; a run of a
/// fresh machine has every page of its heap made by the system, which
/// [page faults](crate::measure::Measurement::page_faults) count.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum MachineMemory {
    /// A new machine for every run, which frees its memory at the end of
    /// the run, inside the time: what a single normalisation costs.
    #[default]
    Fresh,
    /// One normalizer for all the runs of a workload, those to warm up and
    /// the timed ones: from the second run on, what a run costs in a
    /// program that keeps its machine.
    Kept,
}

impl MachineMemory {
    /// Both choices.
    pub const ALL: [Self; 2] = [Self::Fresh, Self::Kept];

    /// The name of the choice, in lower case: what [`FromStr`] reads and
    /// `Display` writes.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Fresh => "fresh",
            Self::Kept => "kept",
        }
    }
}

impl fmt::Display for MachineMemory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// A name that is not the name of a [`MachineMemory`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct UnknownMachineMemory {
    /// The name that was given.
    pub name: String,
}

impl fmt::Display for UnknownMachineMemory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let known: Vec<&str> = MachineMemory::ALL.iter().map(|memory| memory.name()).collect();
        write!(
            formatter,
            "there is no machine memory called `{}`; the choices are {}",
            self.name,
            known.join(", ")
        )
    }
}

impl std::error::Error for UnknownMachineMemory {}

impl FromStr for MachineMemory {
    type Err = UnknownMachineMemory;

    fn from_str(name: &str) -> Result<Self, UnknownMachineMemory> {
        Self::ALL
            .into_iter()
            .find(|memory| memory.name() == name)
            .ok_or_else(|| UnknownMachineMemory { name: name.to_owned() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_choice_reads_back_from_its_name() {
        for memory in MachineMemory::ALL {
            assert_eq!(memory.name().parse(), Ok(memory));
            assert_eq!(memory.to_string(), memory.name());
        }
    }

    #[test]
    fn an_unknown_name_is_refused_with_the_choices() {
        let error = "warm".parse::<MachineMemory>().unwrap_err();
        assert_eq!(error, UnknownMachineMemory { name: "warm".to_owned() });
        assert_eq!(
            error.to_string(),
            "there is no machine memory called `warm`; the choices are fresh, kept"
        );
    }

    #[test]
    fn a_fresh_machine_is_the_default() {
        assert_eq!(MachineMemory::default(), MachineMemory::Fresh);
    }
}
