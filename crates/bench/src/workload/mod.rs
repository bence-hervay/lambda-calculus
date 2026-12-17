//! Workloads: named terms of a chosen size whose results are known.
//!
//! A [`Workload`] is a recipe: given a [`Size`] it builds one or more
//! [`Problem`]s, each a term in a fresh store together with the
//! [`Expectation`] its normal form must meet, and it names the [`Engine`]
//! that is to reduce them. Workloads come in [families](Family), one
//! directory each:
//!
//! | family         | directory        | what it exercises                             |
//! |----------------|------------------|-----------------------------------------------|
//! | `loop`         | [`loops`]        | beta-steps with almost nothing kept alive     |
//! | `church`       | [`church`]       | arithmetic on Church numerals                 |
//! | `scott`        | [`scott`]        | recursion over Scott-encoded data             |
//! | `read-back`    | [`read_back`]    | building a large normal form in the store     |
//! | `store`        | [`store`]        | building a large term in the store directly   |
//! | `binary`       | [`binary`]       | arithmetic on binary numerals                 |
//! | `corpus`       | [`corpus`]       | many small terms taken from elsewhere         |
//! | `library`      | [`library`]      | component-library arithmetic, Church and binary |
//! | `program`      | [`program`]      | a small reduction inside a large program      |
//! | `model`        | [`model`]        | transformers from the component library       |
//! | `side-by-side` | [`side_by_side`] | one term on the machine and on the stepper    |
//! | `diagram`      | [`diagram`]      | frames of a run drawn as a film draws them    |

use std::fmt;

pub mod binary;
pub mod church;
pub mod corpus;
pub mod diagram;
mod engine;
mod error;
pub mod expectation;
mod family;
pub mod library;
pub mod loops;
pub mod model;
mod problem;
pub mod program;
pub mod read_back;
pub mod scott;
pub mod side_by_side;
mod size;
pub mod store;
pub mod terms;

pub use self::engine::Engine;
pub use self::error::WorkloadError;
pub use self::expectation::{Expectation, Mismatch, Reference};
pub use self::family::Family;
pub use self::problem::Problem;
pub use self::size::Size;

/// A named, sized, self-checking piece of work for one engine.
pub struct Workload {
    /// The name, unique among all workloads: the family's name, a slash,
    /// and lower-case words joined by hyphens or further slashes.
    pub name: String,
    /// The family the workload belongs to.
    pub family: Family,
    /// The engine that reduces the terms.
    pub engine: Engine,
    /// One line on what the workload does and why it is here.
    pub summary: String,
    /// What the size counts: `iterations`, `cases`, `the argument`.
    pub size_unit: &'static str,
    /// The size measurements are taken at.
    pub size: Size,
    /// A size at which a run takes no time to speak of, for checking that
    /// the workload still works.
    pub quick_size: Size,
    /// Builds the problems of the workload at a given size.
    pub build: Build,
}

/// How a workload builds its problems: a function of the size.
pub type Build = Box<dyn Fn(Size) -> Result<Vec<Problem>, WorkloadError>>;

impl fmt::Debug for Workload {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { name, family, engine, summary, size_unit, size, quick_size, build: _ } = self;
        formatter
            .debug_struct("Workload")
            .field("name", name)
            .field("family", family)
            .field("engine", engine)
            .field("summary", summary)
            .field("size_unit", size_unit)
            .field("size", size)
            .field("quick_size", quick_size)
            .finish_non_exhaustive()
    }
}

/// Every workload, family by family.
#[must_use]
pub fn all() -> Vec<Workload> {
    Family::ALL.into_iter().flat_map(Family::workloads).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_unique_and_start_with_the_family() {
        let workloads = all();
        for (position, workload) in workloads.iter().enumerate() {
            let prefix = format!("{}/", workload.family.name());
            assert!(workload.name.starts_with(&prefix), "{}", workload.name);
            let rest = &workload.name[prefix.len()..];
            assert!(format!("{workload:?}").contains(&workload.name));
            assert!(
                !rest.is_empty()
                    && rest.chars().all(|character| character.is_ascii_lowercase()
                        || character.is_ascii_digit()
                        || character == '-'
                        || character == '/'),
                "{}",
                workload.name
            );
            for other in &workloads[position + 1..] {
                assert_ne!(workload.name, other.name);
            }
        }
    }

    #[test]
    fn every_family_has_a_workload_and_a_distinct_name() {
        for (position, family) in Family::ALL.iter().enumerate() {
            assert!(!family.workloads().is_empty(), "{family}");
            assert!(family.workloads().iter().all(|workload| workload.family == *family));
            assert_eq!(family.to_string(), family.name());
            for other in &Family::ALL[position + 1..] {
                assert_ne!(family.name(), other.name());
            }
        }
    }

    #[test]
    fn the_quick_size_is_no_larger_than_the_full_one() {
        for workload in all() {
            assert!(workload.quick_size <= workload.size, "{}", workload.name);
            assert!(!workload.summary.is_empty() && !workload.size_unit.is_empty());
        }
    }

    #[test]
    fn every_workload_builds_at_its_quick_size() {
        for workload in all() {
            let problems = (workload.build)(workload.quick_size)
                .unwrap_or_else(|error| panic!("{}: {error}", workload.name));
            assert!(!problems.is_empty(), "{}", workload.name);
            for problem in &problems {
                assert!(problem.store.is_closed(problem.term), "{}", workload.name);
            }
        }
    }
}
