//! Closed forms: the exact counts of the machine, which change when the
//! machine does and are regenerated, with a reason, when they move.

use std::fmt;
use std::ops::RangeInclusive;

use lambda_reduce::{Fuel, MachineOptions};

use super::{Growth, LawFailure, Pattern, Polynomial, Shape};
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
    /// The machine's beta-steps.
    pub beta_steps: Option<Polynomial>,
    /// The machine's instructions.
    pub instructions: Option<Polynomial>,
    /// The thunks the machine created.
    pub thunks: Option<Polynomial>,
}

/// The closed forms of a set of laws, measured on one machine.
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
    machine: MachineOptions,
    forms: Vec<ClosedForm>,
}

impl ClosedForms {
    /// The closed forms of every polynomial law in `laws`, pattern by
    /// pattern, measured in `library` on the machine with the options
    /// `machine`. Laws of another shape have none.
    ///
    /// # Errors
    ///
    /// Fails if a term of a law cannot be measured within `fuel`.
    pub fn measure(
        laws: &[Growth],
        library: &mut Library,
        fuel: Fuel,
        machine: MachineOptions,
    ) -> Result<Self, LawFailure> {
        let mut forms = Vec::new();
        for law in laws {
            if !matches!(law.shape, Shape::Polynomial { .. }) {
                continue;
            }
            for series in law.measure_with(library, fuel, machine)? {
                let fit = |count: fn(&lambda_reduce::MachineMetrics) -> u64| {
                    let counts: Vec<u64> = series.costs.iter().map(count).collect();
                    Polynomial::fit(series.first, &counts)
                };
                forms.push(ClosedForm {
                    law: law.name.to_string(),
                    pattern: series.pattern,
                    sizes: law.sizes.clone(),
                    beta_steps: fit(|cost| cost.beta_steps),
                    instructions: fit(|cost| cost.instructions),
                    thunks: fit(|cost| cost.thunks_created),
                });
            }
        }
        Ok(Self { machine, forms })
    }

    /// The closed forms of every law of the standard library, on the
    /// default machine.
    ///
    /// # Errors
    ///
    /// Fails if a term of a law cannot be measured within
    /// [`DEFAULT_FUEL`].
    pub fn standard() -> Result<Self, LawFailure> {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        Self::measure(&components.laws(), &mut library, DEFAULT_FUEL, MachineOptions::DEFAULT)
    }

    /// The options of the machine the forms were measured on.
    #[must_use]
    pub const fn machine(&self) -> MachineOptions {
        self.machine
    }

    /// The forms, law by law and pattern by pattern.
    #[must_use]
    pub fn forms(&self) -> &[ClosedForm] {
        &self.forms
    }
}

impl fmt::Display for ClosedForms {
    /// A table in Markdown, with the machine's options above it.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            formatter,
            "Measured on the machine with {}. A dash where the counts are no polynomial of \
             degree {} or less.",
            describe_machine(self.machine),
            super::MAXIMUM_DEGREE
        )?;
        writeln!(formatter)?;
        writeln!(formatter, "| law | input | sizes | beta-steps | instructions | thunks |")?;
        writeln!(formatter, "| :-- | :-- | :-- | :-- | :-- | :-- |")?;
        let shown = |form: &Option<Polynomial>| {
            form.as_ref().map_or_else(|| "-".to_owned(), Polynomial::to_string)
        };
        for form in &self.forms {
            writeln!(
                formatter,
                "| `{}` | {} | {} to {} | {} | {} | {} |",
                form.law,
                form.pattern,
                form.sizes.start(),
                form.sizes.end(),
                shown(&form.beta_steps),
                shown(&form.instructions),
                shown(&form.thunks)
            )?;
        }
        Ok(())
    }
}
