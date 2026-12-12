//! Measuring one evaluation.

use std::fmt;

use lambda_reduce::{
    CollectionPolicy, Fuel, MachineConfig, MachineMetrics, Stepper, StepperMetrics, Strategy,
};
use lambda_syntax::{TextLimit, named};
use lambda_term::analysis::{Measurements, measure as measure_term};
use lambda_term::traversal::{FoldMemo, Folded, fold};
use lambda_term::{TermId, TermStore};

use crate::library::run_machine;

/// A limit on the number of nodes an operation may add to a store.
///
/// Shaped like [`Fuel`]: a small value that says exactly what it bounds.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct NodeLimit(usize);

impl NodeLimit {
    /// Half a million nodes.
    pub const DEFAULT: Self = Self(500_000);

    /// No limit but memory.
    pub const UNLIMITED: Self = Self(usize::MAX);

    /// A limit of `nodes` nodes.
    #[must_use]
    pub const fn nodes(nodes: usize) -> Self {
        Self(nodes)
    }

    /// The number of nodes.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}

impl Default for NodeLimit {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Whether a measurement also reduces the term in normal order, and how far
/// that may go.
///
/// The stepper builds every intermediate term and is slower than the
/// machine by orders of magnitude, so it has limits of its own; a term
/// beyond them is still measured, on the machine alone.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NormalOrder {
    /// The term is reduced on the machine only.
    Skipped,
    /// The term is also reduced in normal order, within these limits.
    Within {
        /// The beta-steps the stepper may take.
        fuel: Fuel,
        /// The nodes the stepper may add to its store. It rebuilds the term
        /// around every redex it contracts, so on a large term even a few
        /// steps are expensive; this bounds its time and memory where the
        /// number of steps alone does not.
        nodes: NodeLimit,
    },
}

impl NormalOrder {
    /// Twenty thousand beta-steps and half a million nodes.
    pub const DEFAULT: Self = Self::Within { fuel: Fuel::steps(20_000), nodes: NodeLimit::DEFAULT };
}

impl Default for NormalOrder {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// How a term is measured.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MeasureOptions {
    /// The options of the machine. The counts of a measurement are those of
    /// a machine with these options and of no other.
    pub machine: MachineConfig,
    /// Whether, and how far, the term is also reduced in normal order.
    pub normal_order: NormalOrder,
}

impl MeasureOptions {
    /// The machine as it is by default, and normal order within its
    /// default limits.
    pub const DEFAULT: Self =
        Self { machine: MachineConfig::DEFAULT, normal_order: NormalOrder::DEFAULT };

    /// The machine as it is by default, and nothing else.
    pub const MACHINE_ONLY: Self =
        Self { machine: MachineConfig::DEFAULT, normal_order: NormalOrder::Skipped };
}

impl Default for MeasureOptions {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The options of the machine in words, for the header of a table of costs
/// measured with them.
pub(super) fn describe_machine(options: MachineConfig) -> String {
    // Taken apart in full: an option this sentence does not mention is an
    // option the table would not name.
    let MachineConfig {
        share_closed_subterms,
        collection: CollectionPolicy { minimum_objects, growth_factor },
    } = options;
    format!(
        "closed subterms {}, and garbage collected from {minimum_objects} objects on, then \
         whenever the heap has grown {growth_factor}-fold",
        if share_closed_subterms { "shared" } else { "not shared" }
    )
}

/// What normal-order reduction of a term cost, or why that is not known.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NormalOrderCost {
    /// It was not asked for ([`NormalOrder::Skipped`]).
    Skipped,
    /// The normal form was reached: beta-steps and substitutions, one step
    /// at a time and without sharing.
    Measured(StepperMetrics),
    /// The stepper used up its beta-steps before the normal form.
    OutOfFuel {
        /// The beta-steps it was allowed.
        fuel: Fuel,
    },
    /// The stepper would have added more nodes than it was allowed.
    TooLarge {
        /// The nodes it was allowed.
        limit: NodeLimit,
    },
}

impl NormalOrderCost {
    /// The cost, if the normal form was reached.
    #[must_use]
    pub const fn measured(self) -> Option<StepperMetrics> {
        match self {
            Self::Measured(metrics) => Some(metrics),
            Self::Skipped | Self::OutOfFuel { .. } | Self::TooLarge { .. } => None,
        }
    }
}

/// What it costs to reduce a term to normal form. See the
/// [module documentation](super) for what each number means.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Measurement {
    /// The term that was reduced, measured before reduction.
    pub term: Measurements,
    /// What the machine did: beta-steps with sharing, instructions, thunks.
    pub machine: MachineMetrics,
    /// What normal-order reduction did, or why that is not known.
    pub normal_order: NormalOrderCost,
    /// The normal form, measured.
    pub result: Measurements,
}

/// A [`Measurement`] in the shape this crate reported before it said why
/// normal-order numbers are missing: without them where they are.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Cost {
    /// The term that was reduced, measured before reduction.
    pub term: Measurements,
    /// What the machine did: beta-steps with sharing, instructions, thunks.
    pub machine: MachineMetrics,
    /// What normal-order reduction did, one step at a time and without
    /// sharing: beta-steps and substitutions. `None` if it was skipped or
    /// did not finish within its limits.
    pub normal_order: Option<StepperMetrics>,
    /// The normal form, measured.
    pub result: Measurements,
}

impl From<Measurement> for Cost {
    fn from(measurement: Measurement) -> Self {
        Self {
            term: measurement.term,
            machine: measurement.machine,
            normal_order: measurement.normal_order.measured(),
            result: measurement.result,
        }
    }
}

/// The limits of a measurement, as one bundle: what this crate took before
/// a measurement was given its fuel and its [`MeasureOptions`] separately.
/// Nothing in this crate reads it any more.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Budget {
    /// The beta-steps the machine may take.
    pub machine: Fuel,
    /// The beta-steps the normal-order stepper may take; zero skips it.
    pub normal_order: Fuel,
    /// The number of nodes the stepper may add to its store.
    pub normal_order_nodes: usize,
}

impl Budget {
    /// Ten million beta-steps for the machine: [`DEFAULT_FUEL`]. Twenty
    /// thousand beta-steps and half a million nodes for the stepper:
    /// [`NormalOrder::DEFAULT`].
    pub const DEFAULT: Self = Self {
        machine: DEFAULT_FUEL,
        normal_order: Fuel::steps(20_000),
        normal_order_nodes: NodeLimit::DEFAULT.get(),
    };

    /// The fuel of the machine and the options that say the rest.
    #[must_use]
    pub const fn options(self) -> (Fuel, MeasureOptions) {
        let normal_order = if self.normal_order.get() == 0 {
            NormalOrder::Skipped
        } else {
            NormalOrder::Within {
                fuel: self.normal_order,
                nodes: NodeLimit::nodes(self.normal_order_nodes),
            }
        };
        (self.machine, MeasureOptions { machine: MachineConfig::DEFAULT, normal_order })
    }
}

impl Default for Budget {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The fuel a measurement gives the machine where nothing else is asked
/// for: ten million beta-steps.
pub const DEFAULT_FUEL: Fuel = Fuel::steps(10_000_000);

/// Why a term could not be measured.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CostError {
    /// The machine did not reach a normal form within its fuel.
    OutOfFuel {
        /// The beta-steps the machine was allowed.
        fuel: Fuel,
    },
    /// The machine and the stepper arrived at different normal forms. One of
    /// the engines is wrong: this is a defect in `lambda-reduce`, never a
    /// property of the term.
    EnginesDisagree {
        /// The normal form of the machine, printed, or its size if it is
        /// too large to be worth reading.
        machine: String,
        /// The normal form of the stepper, likewise.
        normal_order: String,
    },
}

/// Measures the reduction of `term` to normal form, with the default
/// [`MeasureOptions`].
///
/// The measurement works on a private copy of the term, so `store` is left
/// untouched: neither the normal form nor the stepper's intermediate terms
/// are added to it.
///
/// # Errors
///
/// Fails if the machine needs more than `fuel` beta-steps.
pub fn measure(store: &TermStore, term: TermId, fuel: Fuel) -> Result<Measurement, CostError> {
    measure_with(store, term, fuel, MeasureOptions::DEFAULT)
}

/// [`measure`] with a choice of the machine's options and of what normal
/// order may spend.
///
/// # Errors
///
/// Fails if the machine needs more than `fuel` beta-steps, and if the two
/// engines disagree about the normal form.
pub fn measure_with(
    store: &TermStore,
    term: TermId,
    fuel: Fuel,
    options: MeasureOptions,
) -> Result<Measurement, CostError> {
    let mut scratch = TermStore::new();
    let term = transplant(store, term, &mut scratch);
    let term_measurements = measure_term(&scratch, term);

    // The stepper goes first so that the nodes it reports as created are
    // not ones the machine left behind.
    let (stepped_to, normal_order) = step_in_normal_order(&mut scratch, term, options.normal_order);

    let normalized = run_machine(&mut scratch, term, fuel, options.machine)
        .map_err(|out_of_fuel| CostError::OutOfFuel { fuel: out_of_fuel.fuel })?;
    if let Some(stepped_to) = stepped_to
        && stepped_to != normalized.term
    {
        const LONGEST_PRINTED_TERM: TextLimit = TextLimit::bytes(400);
        let printed = |term| named::bounded(&scratch, term, LONGEST_PRINTED_TERM).to_string();
        return Err(CostError::EnginesDisagree {
            machine: printed(normalized.term),
            normal_order: printed(stepped_to),
        });
    }
    Ok(Measurement {
        term: term_measurements,
        machine: normalized.metrics,
        normal_order,
        result: measure_term(&scratch, normalized.term),
    })
}

/// Reduces `term` in normal order, one step at a time. Returns the normal
/// form if it was reached, and what that cost or why it was not.
fn step_in_normal_order(
    store: &mut TermStore,
    term: TermId,
    limits: NormalOrder,
) -> (Option<TermId>, NormalOrderCost) {
    let NormalOrder::Within { fuel, nodes } = limits else {
        return (None, NormalOrderCost::Skipped);
    };
    let nodes_before = store.len();
    let mut stepper = Stepper::new(Strategy::NormalOrder);
    let mut metrics = StepperMetrics::default();
    let mut current = term;
    loop {
        let nodes_created = store.len() - nodes_before;
        metrics.nodes_created = nodes_created as u64;
        if store.is_normal(current) {
            return (Some(current), NormalOrderCost::Measured(metrics));
        }
        if metrics.beta_steps == fuel.get() {
            return (None, NormalOrderCost::OutOfFuel { fuel });
        }
        if nodes_created > nodes.get() {
            return (None, NormalOrderCost::TooLarge { limit: nodes });
        }
        let step = stepper
            .step(store, current)
            .expect("a term that is not normal has a redex to contract");
        metrics.beta_steps += 1;
        metrics.substitutions = metrics.substitutions.saturating_add(step.occurrences);
        current = step.term;
    }
}

/// Copies `term` from one store into another, keeping its sharing.
fn transplant(source: &TermStore, term: TermId, target: &mut TermStore) -> TermId {
    let mut copies: FoldMemo<TermId> = FoldMemo::default();
    fold(source, term, &mut copies, |_, folded| match folded {
        Folded::Var(index) => target.var(index),
        Folded::Abs(body) => target.abs(body),
        Folded::App(function, argument) => target.app(function, argument),
    })
}

impl fmt::Display for CostError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfFuel { fuel } => {
                write!(formatter, "no normal form within {} beta-steps", fuel.get())
            }
            Self::EnginesDisagree { machine, normal_order } => write!(
                formatter,
                "the machine and the stepper reached different normal forms: {machine} on the \
                 machine, {normal_order} in normal order"
            ),
        }
    }
}

impl std::error::Error for CostError {}
