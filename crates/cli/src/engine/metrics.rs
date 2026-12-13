//! What a run cost, whichever engine ran it.

use lambda_reduce::{MachineMetrics, StepperMetrics};

use crate::report::{Record, Value};

/// What the specification can say about its run.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct SpecificationMetrics {
    /// The number of normal-order beta-steps performed.
    pub beta_steps: u64,
}

/// The metrics of a run, as the engine that performed it counts them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Metrics {
    /// The costs of the machine.
    Machine(MachineMetrics),
    /// The costs of the stepper.
    Stepper(StepperMetrics),
    /// The one cost of the specification.
    Specification(SpecificationMetrics),
}

impl Metrics {
    /// The number of beta-steps performed, the one cost every engine
    /// counts.
    #[must_use]
    pub const fn beta_steps(&self) -> u64 {
        match self {
            Self::Machine(metrics) => metrics.beta_steps,
            Self::Stepper(metrics) => metrics.beta_steps,
            Self::Specification(metrics) => metrics.beta_steps,
        }
    }

    /// Every count, under the name its field has in `lambda-reduce`.
    ///
    /// The fields are taken apart without `..`, so a metric added to an
    /// engine does not compile here until it is reported.
    #[must_use]
    pub fn record(&self) -> Record {
        match *self {
            Self::Machine(MachineMetrics {
                beta_steps,
                instructions,
                thunks_created,
                thunks_forced,
                read_back_steps,
                collections,
                peak_survivors,
                peak_heap_objects,
            }) => Record::new()
                .with("beta_steps", Value::Count(beta_steps))
                .with("instructions", Value::Count(instructions))
                .with("thunks_created", Value::Count(thunks_created))
                .with("thunks_forced", Value::Count(thunks_forced))
                .with("read_back_steps", Value::Count(read_back_steps))
                .with("collections", Value::Count(collections))
                .with("peak_survivors", Value::size(peak_survivors))
                .with("peak_heap_objects", Value::size(peak_heap_objects)),
            Self::Stepper(StepperMetrics { beta_steps, substitutions, nodes_created }) => {
                Record::new()
                    .with("beta_steps", Value::Count(beta_steps))
                    .with("substitutions", Value::saturating(substitutions))
                    .with("nodes_created", Value::Count(nodes_created))
            }
            Self::Specification(SpecificationMetrics { beta_steps }) => {
                Record::new().with("beta_steps", Value::Count(beta_steps))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_engine_reports_its_beta_steps_first() {
        let all = [
            Metrics::Machine(MachineMetrics { beta_steps: 4, ..Default::default() }),
            Metrics::Stepper(StepperMetrics { beta_steps: 4, ..Default::default() }),
            Metrics::Specification(SpecificationMetrics { beta_steps: 4 }),
        ];
        for metrics in all {
            assert_eq!(metrics.beta_steps(), 4);
            let record = metrics.record();
            assert_eq!(record.fields()[0], ("beta_steps".to_owned(), Value::Count(4)));
        }
    }

    #[test]
    fn a_saturated_count_of_substitutions_is_reported_as_a_lower_bound() {
        let metrics = Metrics::Stepper(StepperMetrics {
            beta_steps: 2,
            substitutions: u64::MAX,
            nodes_created: 1,
        });
        let record = metrics.record();
        assert_eq!(record.fields()[1], ("substitutions".to_owned(), Value::AtLeast(u64::MAX)));
        assert_eq!(record.fields().len(), 3);
    }
}
