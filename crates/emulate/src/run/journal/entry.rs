//! An entry of a journal: one application of a component, and what its
//! arguments were.

use lambda_library::evaluation::{Descents, Passings, Stage};
use lambda_reduce::MachineMetrics;

use super::value::ValueId;
use crate::model::Position;

/// A handle into one of a journal's tables, counted from zero in the
/// order the table grew.
macro_rules! handle {
    ($(#[$meta:meta])* $name:ident, $what:literal) => {
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
        pub struct $name(u32);

        impl $name {
            /// The place in its table.
            #[must_use]
            pub const fn index(self) -> usize {
                self.0 as usize
            }

            /// The handle of place `index`.
            ///
            /// # Panics
            ///
            #[doc = concat!("Panics if `index` is 2³² or more, more ", $what, " than a journal holds.")]
            #[must_use]
            pub fn new(index: usize) -> Self {
                Self(u32::try_from(index).expect(concat!("fewer than 2^32 ", $what)))
            }
        }
    };
}

handle!(
    /// Where an entry is in its journal: the order the applications began.
    EntryIndex,
    "entries"
);
handle!(
    /// A component a journal has met, by its identity.
    ComponentId,
    "components"
);
handle!(
    /// A name a run gave a large input: a constant or a kept list.
    NameId,
    "names"
);
handle!(
    /// One history of a kept list: the entries it had, in order, from its
    /// start or from where it was last cut back.
    KeptId,
    "kept lists"
);
handle!(
    /// A definition of the library a run applied to a value to prepare it.
    DefinitionId,
    "definitions"
);

/// What reducing an application cost on the machine.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
pub struct Cost {
    /// Beta-steps.
    pub beta_steps: u64,
    /// Instructions.
    pub instructions: u64,
    /// Steps of reading the normal form back.
    pub read_back_steps: u64,
}

impl Cost {
    /// The cost the machine's metrics state.
    #[must_use]
    pub const fn of(metrics: &MachineMetrics) -> Self {
        Self {
            beta_steps: metrics.beta_steps,
            instructions: metrics.instructions,
            read_back_steps: metrics.read_back_steps,
        }
    }
}

/// One argument of an application, by what stands for it in the journal.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Argument {
    /// A value no earlier entry returned, kept once by its canonical
    /// term.
    Value(ValueId),
    /// The result of an earlier entry, the first that returned it: the
    /// stream, a product, what a head received.
    Result(EntryIndex),
    /// A constant held by name: a matrix of weights, a table.
    Constant(NameId),
    /// A constant held by name with a term built for it once: a
    /// vocabulary, a sampling table.
    Built(NameId),
    /// The first `length` entries of a kept list.
    Kept {
        /// The list's history.
        list: KeptId,
        /// How many of its entries.
        length: u32,
    },
    /// One row of a matrix held by name, as a product descended into
    /// passes it to its dot products: the subterm of the matrix's term,
    /// kept in the journal by the two numbers alone.
    Row {
        /// The matrix.
        matrix: NameId,
        /// The row.
        row: u32,
    },
    /// One entry of a kept list, as a head descended into passes a key
    /// or a value it holds to its dot products.
    Entry {
        /// The list's history.
        list: KeptId,
        /// The entry, from the first.
        entry: u32,
    },
    /// A value with a definition of the library applied to it, made once
    /// a step and read by every application of the step that takes it: a
    /// vector a product prepares once for all its rows.
    Prepared {
        /// The definition.
        by: DefinitionId,
        /// The value.
        from: Source,
    },
}

/// What a prepared value was prepared from: a value as an argument names
/// one, held as the session holds it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Source {
    /// A value no earlier entry returned.
    Value(ValueId),
    /// The result of an earlier entry.
    Result(EntryIndex),
    /// A row of a matrix held by name.
    Row {
        /// The matrix.
        matrix: NameId,
        /// The row.
        row: u32,
    },
    /// An entry of a kept list.
    Entry {
        /// The list's history.
        list: KeptId,
        /// The entry, from the first.
        entry: u32,
    },
}

impl From<Source> for Argument {
    fn from(source: Source) -> Self {
        match source {
            Source::Value(value) => Self::Value(value),
            Source::Result(entry) => Self::Result(entry),
            Source::Row { matrix, row } => Self::Row { matrix, row },
            Source::Entry { list, entry } => Self::Entry { list, entry },
        }
    }
}

/// The first argument of an entry in the journal's table of arguments,
/// and how many there are.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Arguments {
    /// The place of the first.
    pub first: u32,
    /// How many.
    pub count: u32,
}

/// One application of a component, as the run made it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Entry {
    /// The component applied.
    pub component: ComponentId,
    /// How the run computed it.
    pub stage: Stage,
    /// How many descents enclose it.
    pub descents: Descents,
    /// The application it was made by, descended into, if any.
    pub parent: Option<EntryIndex>,
    /// The position of the run it belongs to.
    pub position: Position,
    /// Its arguments.
    pub arguments: Arguments,
    /// What it gave; none if it did not finish, as when its reduction and
    /// its native definition disagreed.
    pub result: Option<ValueId>,
    /// How each argument reached the reduction, if the run reduced it:
    /// entered for it alone, its term a binding of its own, or a root held
    /// from before, a binding it shares with every application that reads
    /// the root. The two are different programs with the same normal
    /// forms and different costs.
    pub passings: Option<Passings>,
    /// What reducing it cost the run, if the run reduced it: the cost of
    /// the binding in the run, which shares with the applications before
    /// it whatever the run's machine shares.
    pub cost_in_run: Option<Cost>,
    /// What reducing it costs alone, rebuilt from the journal on a machine
    /// of its own, once that has been done. The two differ by what the
    /// run's machine shared.
    pub cost_alone: Option<Cost>,
}
