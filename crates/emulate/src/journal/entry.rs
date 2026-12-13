//! An entry of a journal: one step of a run.

use lambda_reduce::MachineMetrics;

use super::recipe::NodeIndex;
use super::value::ValueId;
use crate::staged::{Policy, Step};

/// Where an entry is in its journal.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct EntryIndex(u32);

impl EntryIndex {
    /// The place, counted from zero in the order the steps ran.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// The entry at `index`.
    ///
    /// # Panics
    ///
    /// Panics if `index` is 2³² or more, more entries than a journal holds.
    #[must_use]
    pub fn new(index: usize) -> Self {
        Self(u32::try_from(index).expect("fewer than 2^32 entries"))
    }
}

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

/// How a step's result was found in the run.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Computed {
    /// Natively only.
    Native,
    /// By reducing the application only.
    Reduced,
    /// Both, and they agreed.
    Compared,
}

/// The application a step made, by its recipe.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Application {
    /// The first node of the recipe; its nodes follow one another up to
    /// the root.
    pub first: NodeIndex,
    /// The node that is the whole application, the last of the recipe.
    pub root: NodeIndex,
    /// What it reduces to: the step's result.
    pub result: ValueId,
}

/// One step of a run.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Entry {
    /// The kind of step.
    pub step: Step,
    /// The policy it ran under.
    pub policy: Policy,
    /// How its result was found.
    pub computed: Computed,
    /// The scalar operations it counts as.
    pub operations: u64,
    /// Its application, if its kind has a term.
    pub application: Option<Application>,
    /// What reducing its application costs: known if the run reduced it,
    /// or once it has been unpacked and reduced since.
    pub cost: Option<Cost>,
}
