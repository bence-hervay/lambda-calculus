//! The same term on the machine and on the stepper.
//!
//! Each term here is one of another family at a size the normal-order
//! stepper can finish, measured once per engine. The two rows of a pair
//! compare by time alone. Their beta-step counts are not the same quantity:
//! the stepper contracts one redex of the term per step and copies the
//! argument to every occurrence, the machine binds the argument once and
//! shares it, so the stepper may take any number of steps for one of the
//! machine's.

use lambda_reduce::Fuel;

use super::{Engine, Family, Problem, Size, Workload, WorkloadError, binary, church, loops, scott};

/// The beta-steps either engine may take before the run counts as failed.
/// Normal order needs fewer than a million for every pair at its full size.
pub const FUEL: Fuel = Fuel::steps(20_000_000);

/// One term measured on both engines.
struct Pair {
    /// The names of the two workloads: the machine's, then the stepper's.
    names: [&'static str; 2],
    summary: &'static str,
    size_unit: &'static str,
    size: Size,
    quick_size: Size,
    build: fn(Size) -> Result<Vec<Problem>, WorkloadError>,
}

impl Pair {
    fn workloads(&self) -> [Workload; 2] {
        let [machine, stepper] = self.names;
        [(machine, Engine::Machine), (stepper, Engine::NormalOrder)].map(|(name, engine)| {
            Workload {
                name: name.to_owned(),
                family: Family::SideBySide,
                engine,
                summary: self.summary.to_owned(),
                size_unit: self.size_unit,
                size: self.size,
                quick_size: self.quick_size,
                build: Box::new(self.build),
            }
        })
    }
}

/// Limits the fuel of problems built for another family.
fn limited(problems: Result<Vec<Problem>, WorkloadError>) -> Result<Vec<Problem>, WorkloadError> {
    let mut problems = problems?;
    for problem in &mut problems {
        problem.fuel = FUEL;
    }
    Ok(problems)
}

fn flip(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    limited(loops::flip::problems(size))
}

fn church_fibonacci(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    limited(church::fibonacci::problems(size))
}

fn scott_fibonacci(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    limited(scott::fibonacci::problems(size))
}

fn binary_counter(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    limited(binary::counter::problems(size))
}

/// The workloads of the family: the machine's and the stepper's of each
/// pair, next to each other.
#[must_use]
pub fn workloads() -> Vec<Workload> {
    let pairs = [
        Pair {
            names: ["side-by-side/flip/machine", "side-by-side/flip/normal-order"],
            summary: "loop/flip on both engines",
            size_unit: "iterations",
            size: Size::new(2_000),
            quick_size: Size::new(20),
            build: flip,
        },
        Pair {
            names: [
                "side-by-side/church-fibonacci/machine",
                "side-by-side/church-fibonacci/normal-order",
            ],
            summary: "church/fibonacci on both engines",
            size_unit: "the argument",
            size: Size::new(8),
            quick_size: Size::new(3),
            build: church_fibonacci,
        },
        Pair {
            names: [
                "side-by-side/scott-fibonacci/machine",
                "side-by-side/scott-fibonacci/normal-order",
            ],
            summary: "scott/fibonacci on both engines",
            size_unit: "the argument",
            size: Size::new(10),
            quick_size: Size::new(3),
            build: scott_fibonacci,
        },
        Pair {
            names: [
                "side-by-side/binary-counter/machine",
                "side-by-side/binary-counter/normal-order",
            ],
            summary: "binary/counter on both engines",
            size_unit: "increments",
            size: Size::new(256),
            quick_size: Size::new(8),
            build: binary_counter,
        },
    ];
    pairs.iter().flat_map(Pair::workloads).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_two_workloads_of_a_pair_differ_in_engine_and_name_only() {
        let workloads = workloads();
        assert_eq!(workloads.len() % 2, 0);
        for pair in workloads.chunks(2) {
            let [machine, stepper] = pair else {
                panic!("the workloads come in pairs");
            };
            assert_eq!(machine.engine, Engine::Machine);
            assert_eq!(stepper.engine, Engine::NormalOrder);
            assert_eq!(
                machine.name.strip_suffix("/machine"),
                stepper.name.strip_suffix("/normal-order")
            );
            assert!(machine.name.ends_with("/machine"), "{}", machine.name);
            assert_eq!(machine.size, stepper.size);
            assert_eq!(machine.quick_size, stepper.quick_size);
        }
    }

    #[test]
    fn every_problem_carries_the_fuel_limit() {
        for workload in workloads() {
            for problem in (workload.build)(workload.quick_size).unwrap() {
                assert_eq!(problem.fuel, FUEL, "{}", workload.name);
            }
        }
    }
}
