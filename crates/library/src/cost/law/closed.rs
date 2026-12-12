//! Closed forms: the exact counts of the machine, which change when the
//! machine does and are regenerated, with a reason, when they move.

use std::fmt;
use std::ops::RangeInclusive;

use lambda_reduce::{Fuel, MachineOptions};

use super::{Growth, LawFailure, Pattern, Polynomial, Shape, Unit};
use crate::StandardLibrary;
use crate::cost::DEFAULT_FUEL;
use crate::cost::measure::describe_machine;
use crate::library::Library;

/// The exact cost of a polynomial [`Growth`] law on one pattern: each count
/// of the machine as a polynomial in the size `k`, where it is one.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ClosedForm {
    /// The name of the law.
    pub law: String,
    /// The pattern of its inputs.
    pub pattern: Pattern,
    /// The sizes it was measured at.
    pub sizes: RangeInclusive<u64>,
    /// The machine it was measured on, the law's own.
    pub machine: MachineOptions,
    /// The machine's beta-steps.
    pub beta_steps: Option<Polynomial>,
    /// The machine's instructions.
    pub instructions: Option<Polynomial>,
    /// The thunks the machine created.
    pub thunks: Option<Polynomial>,
    /// The most heap objects that survived a collection: zero on a machine
    /// that never collected.
    pub peak_survivors: Option<Polynomial>,
}

impl ClosedForm {
    /// The count in `unit`, as a polynomial if it is one.
    #[must_use]
    pub const fn count(&self, unit: Unit) -> Option<&Polynomial> {
        match unit {
            Unit::BetaSteps => self.beta_steps.as_ref(),
            Unit::Instructions => self.instructions.as_ref(),
            Unit::Thunks => self.thunks.as_ref(),
            Unit::PeakSurvivors => self.peak_survivors.as_ref(),
        }
    }
}

/// The closed forms of a set of laws, each measured on its own machine.
///
/// The table of the standard library is pinned by a test against the file
/// `closed_forms.md` in this directory, as the cost table is. After a
/// change to the machine or to a definition that moves the numbers,
/// regenerate it and say in the commit why they moved:
///
/// ```sh
/// cargo run -p lambda-library --example cost_table closed-forms \
///     > crates/library/src/cost/law/closed_forms.md
/// ```
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ClosedForms {
    forms: Vec<ClosedForm>,
}

impl ClosedForms {
    /// The closed forms of every polynomial law in `laws`, pattern by
    /// pattern, measured in `library` on the machine of each law. Laws of
    /// another shape have none.
    ///
    /// # Errors
    ///
    /// Fails if a term of a law cannot be measured within `fuel`.
    pub fn measure(laws: &[Growth], library: &mut Library, fuel: Fuel) -> Result<Self, LawFailure> {
        let mut forms = Vec::new();
        for law in laws {
            if !matches!(law.shape, Shape::Polynomial { .. }) {
                continue;
            }
            for series in law.measure(library, fuel)? {
                let fit = |unit: Unit| Polynomial::fit(series.first, &series.counts(unit));
                forms.push(ClosedForm {
                    law: law.name.to_string(),
                    pattern: series.pattern,
                    sizes: law.sizes.clone(),
                    machine: law.machine,
                    beta_steps: fit(Unit::BetaSteps),
                    instructions: fit(Unit::Instructions),
                    thunks: fit(Unit::Thunks),
                    peak_survivors: fit(Unit::PeakSurvivors),
                });
            }
        }
        Ok(Self { forms })
    }

    /// The closed forms of every law of the standard library.
    ///
    /// # Errors
    ///
    /// Fails if a term of a law cannot be measured within
    /// [`DEFAULT_FUEL`].
    pub fn standard() -> Result<Self, LawFailure> {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let laws: Vec<Growth> =
            components.laws().iter().filter_map(|listed| listed.law.growth().cloned()).collect();
        Self::measure(&laws, &mut library, DEFAULT_FUEL)
    }

    /// The machines the forms were measured on, each once, in the order of
    /// their first form.
    #[must_use]
    pub fn machines(&self) -> Vec<MachineOptions> {
        let mut machines: Vec<MachineOptions> = Vec::new();
        for form in &self.forms {
            if !machines.contains(&form.machine) {
                machines.push(form.machine);
            }
        }
        machines
    }

    /// The forms, law by law and pattern by pattern.
    #[must_use]
    pub fn forms(&self) -> &[ClosedForm] {
        &self.forms
    }
}

impl fmt::Display for ClosedForms {
    /// Tables in Markdown, one for each machine, with its options above it.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            formatter,
            "A dash where the counts are no polynomial of degree {} or less.",
            super::MAXIMUM_DEGREE
        )?;
        let shown =
            |form: Option<&Polynomial>| form.map_or_else(|| "-".to_owned(), Polynomial::to_string);
        for machine in self.machines() {
            writeln!(formatter)?;
            writeln!(formatter, "On the machine with {}:", describe_machine(machine))?;
            writeln!(formatter)?;
            write!(formatter, "| law | input | sizes |")?;
            for unit in Unit::ALL {
                write!(formatter, " {unit} |")?;
            }
            writeln!(formatter)?;
            writeln!(formatter, "| :-- | :-- | :-- |{}", " :-- |".repeat(Unit::ALL.len()))?;
            for form in self.forms.iter().filter(|form| form.machine == machine) {
                write!(
                    formatter,
                    "| `{}` | {} | {} to {} |",
                    form.law,
                    form.pattern,
                    form.sizes.start(),
                    form.sizes.end()
                )?;
                for unit in Unit::ALL {
                    write!(formatter, " {} |", shown(form.count(unit)))?;
                }
                writeln!(formatter)?;
            }
        }
        Ok(())
    }
}
