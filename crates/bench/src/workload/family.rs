//! The families workloads are grouped into.

use std::fmt;

use super::{
    Workload, binary, church, corpus, library, loops, model, program, read_back, scott,
    side_by_side,
};

/// A group of workloads that exercise the same thing. Each family is a
/// directory of [`workload`](super), and the first part of the name of each
/// of its workloads.
///
/// One more family is expected, from a crate that is still being reworked:
/// `diagram`, laying out and rasterising diagrams. It will be a directory,
/// a variant here and an arm in [`workloads`](Self::workloads) like the
/// others, and because it is not a reduction it also needs an
/// [`Engine`](super::Engine) of its own and two more
/// [`Counter`](crate::measure::Counter)s, segments and pixels, whose rates
/// the reports then show as they show beta-steps per second.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Family {
    /// Loops that do nothing but beta-steps and keep almost nothing alive.
    Loop,
    /// Arithmetic on Church numerals.
    Church,
    /// Recursion over Scott-encoded data.
    Scott,
    /// Results so large that building them in the store is the work.
    ReadBack,
    /// Arithmetic on binary numerals.
    Binary,
    /// Suites of terms with known normal forms, taken from elsewhere.
    Corpus,
    /// Arithmetic assembled from the component library, on Church and on
    /// binary numerals.
    Library,
    /// Terms that are large before anything is reduced.
    Program,
    /// Transformers from the component library, run as one term.
    Model,
    /// The same term on the machine and on the stepper.
    SideBySide,
}

impl Family {
    /// Every family, in the order reports list them.
    pub const ALL: [Self; 10] = [
        Self::Loop,
        Self::Church,
        Self::Scott,
        Self::ReadBack,
        Self::Binary,
        Self::Corpus,
        Self::Library,
        Self::Program,
        Self::Model,
        Self::SideBySide,
    ];

    /// A stable, machine-readable name: lower-case words joined by hyphens.
    /// The name of every workload of the family starts with it.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Loop => "loop",
            Self::Church => "church",
            Self::Scott => "scott",
            Self::ReadBack => "read-back",
            Self::Binary => "binary",
            Self::Corpus => "corpus",
            Self::Library => "library",
            Self::Program => "program",
            Self::Model => "model",
            Self::SideBySide => "side-by-side",
        }
    }

    /// The workloads of the family.
    #[must_use]
    pub fn workloads(self) -> Vec<Workload> {
        match self {
            Self::Loop => loops::workloads(),
            Self::Church => church::workloads(),
            Self::Scott => scott::workloads(),
            Self::ReadBack => read_back::workloads(),
            Self::Binary => binary::workloads(),
            Self::Corpus => corpus::workloads(),
            Self::Library => library::workloads(),
            Self::Program => program::workloads(),
            Self::Model => model::workloads(),
            Self::SideBySide => side_by_side::workloads(),
        }
    }
}

impl fmt::Display for Family {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}
