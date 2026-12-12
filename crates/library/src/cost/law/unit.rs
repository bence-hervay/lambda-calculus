//! What a law counts.

use lambda_reduce::MachineMetrics;
use lambda_term::option::named_option;

/// What a [`Growth`](super::Growth) law counts: one of the counts of the
/// machine.
///
/// Work is counted in beta-steps, which no change to how the machine runs
/// moves, and also in the machine's own instructions and thunks. Memory is
/// counted in peak survivors, which only a machine that collects at the
/// sizes of the law can see: a law in that unit carries a collection
/// policy of its own.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Unit {
    /// Beta-steps: times an abstraction received an argument.
    BetaSteps,
    /// The instructions the machine executed.
    Instructions,
    /// The thunks the machine created, one for every argument suspended.
    Thunks,
    /// The most heap objects that survived one collection: the memory a
    /// reduction keeps, as often as the machine looks. Zero where the
    /// machine never collected.
    PeakSurvivors,
}

named_option! {
    Unit: "unit" {
        BetaSteps => "beta-steps",
        Instructions => "instructions",
        Thunks => "thunks",
        PeakSurvivors => "peak-survivors",
    }
}

impl Unit {
    /// The count in this unit of a run whose costs are `metrics`.
    ///
    /// ```
    /// use lambda_library::cost::law::Unit;
    /// use lambda_reduce::MachineMetrics;
    ///
    /// let metrics = MachineMetrics { beta_steps: 7, peak_survivors: 3, ..MachineMetrics::default() };
    /// assert_eq!([Unit::BetaSteps, Unit::PeakSurvivors].map(|unit| unit.count(&metrics)), [7, 3]);
    /// assert_eq!(Unit::PeakSurvivors.to_string(), "peak-survivors");
    /// ```
    #[must_use]
    pub fn count(self, metrics: &MachineMetrics) -> u64 {
        match self {
            Self::BetaSteps => metrics.beta_steps,
            Self::Instructions => metrics.instructions,
            Self::Thunks => metrics.thunks_created,
            Self::PeakSurvivors => u64::try_from(metrics.peak_survivors).unwrap_or(u64::MAX),
        }
    }
}
