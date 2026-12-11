use std::cmp::Ordering;

use lambda_reduce::{Fuel, MachineMetrics};
use lambda_term::analysis::measure as measure_term;

use super::*;
use crate::components::Components;
use crate::encoding::Encoding;
use crate::library::Library;
use crate::typed::{Binary, Boolean, Church, Comparison};

/// A library and a way to ask what a workload costs on the machine.
struct Bench {
    library: Library,
    components: Components,
}

impl Bench {
    fn new() -> Self {
        let (library, components) = Library::standard();
        Self { library, components }
    }

    fn machine(&mut self, operation: Operation, numerals: Numerals, number: u64) -> MachineMetrics {
        self.cost(operation, numerals, number, Budget::machine_only(Fuel::steps(5_000_000))).machine
    }

    fn cost(
        &mut self,
        operation: Operation,
        numerals: Numerals,
        number: u64,
        budget: Budget,
    ) -> Cost {
        let term = operation.term(numerals, number, &mut self.library, &self.components);
        measure(self.library.store(), term, budget)
            .unwrap_or_else(|error| panic!("{operation} on {numerals} {number}: {error}"))
    }

    fn beta_steps(&mut self, operation: Operation, numerals: Numerals, number: u64) -> u64 {
        self.machine(operation, numerals, number).beta_steps
    }

    fn crossover(&mut self, operation: Operation, limit: u64) -> Crossover {
        crossover(&mut self.library, &self.components, operation, limit, Fuel::steps(5_000_000))
            .unwrap_or_else(|error| panic!("{operation}: {error}"))
    }
}

/// How many times as large `larger` is as `smaller`.
fn ratio(larger: u64, smaller: u64) -> f64 {
    larger as f64 / smaller as f64
}

/// The number of `bits` bits that makes the operation work hardest: all
/// ones, or for the predecessor a one and zeros.
fn hardest(operation: Operation, bits: u32) -> u64 {
    match operation {
        Operation::Predecessor => 1 << (bits - 1),
        Operation::Successor
        | Operation::Add
        | Operation::Multiply
        | Operation::Compare
        | Operation::Equal
        | Operation::Factorial
        | Operation::DotProduct => (1 << bits) - 1,
    }
}

mod growth {
    use super::*;

    #[test]
    fn binary_operations_that_walk_the_bits_double_when_the_bits_double() {
        let mut bench = Bench::new();
        for operation in [
            Operation::Successor,
            Operation::Predecessor,
            Operation::Add,
            Operation::Compare,
            Operation::Equal,
        ] {
            let costs: Vec<MachineMetrics> = [8, 16, 32]
                .map(|bits| bench.machine(operation, Numerals::Binary, hardest(operation, bits)))
                .to_vec();
            for pair in costs.windows(2) {
                let beta_steps = ratio(pair[1].beta_steps, pair[0].beta_steps);
                let instructions = ratio(pair[1].instructions, pair[0].instructions);
                assert!(
                    (1.7..=2.2).contains(&beta_steps),
                    "{operation}: {beta_steps} in beta-steps"
                );
                assert!((1.7..=2.2).contains(&instructions), "{operation}: {instructions}");
            }
            // And the absolute cost is a few beta-steps per bit.
            let per_bit = ratio(costs[2].beta_steps, 32);
            assert!((4.0..=24.0).contains(&per_bit), "{operation}: {per_bit} beta-steps per bit");
        }
    }

    #[test]
    fn binary_multiplication_quadruples_when_the_bits_double() {
        let mut bench = Bench::new();
        let costs: Vec<MachineMetrics> = [8, 16, 32]
            .map(|bits| bench.machine(Operation::Multiply, Numerals::Binary, (1 << bits) - 1))
            .to_vec();
        for pair in costs.windows(2) {
            let beta_steps = ratio(pair[1].beta_steps, pair[0].beta_steps);
            let instructions = ratio(pair[1].instructions, pair[0].instructions);
            assert!((3.0..=4.5).contains(&beta_steps), "{beta_steps} in beta-steps");
            assert!((3.0..=4.5).contains(&instructions), "{instructions} in instructions");
        }
        // The square of a 32-bit number, in fewer beta-steps than the
        // predecessor of a Church numeral for ten thousand.
        assert!(costs[2].beta_steps < 20_000, "{}", costs[2].beta_steps);
    }

    #[test]
    fn the_cost_of_binary_arithmetic_depends_on_the_bits_not_on_the_number() {
        let mut bench = Bench::new();
        // A one and thirty-one zeros: nothing to carry.
        let sparse = bench.beta_steps(Operation::Successor, Numerals::Binary, 1 << 31);
        // Thirty-two ones: a carry through every bit.
        let dense = bench.beta_steps(Operation::Successor, Numerals::Binary, (1 << 32) - 1);
        assert!(sparse < 20, "{sparse}");
        assert!(dense > 10 * sparse, "{dense} and {sparse}");
        // Squaring costs an addition per one bit.
        let sparse = bench.beta_steps(Operation::Multiply, Numerals::Binary, 1 << 31);
        let dense = bench.beta_steps(Operation::Multiply, Numerals::Binary, (1 << 32) - 1);
        assert!(dense > 5 * sparse, "{dense} and {sparse}");
    }

    #[test]
    fn church_successor_and_addition_take_constant_beta_steps_and_linear_instructions() {
        let mut bench = Bench::new();
        for operation in [Operation::Successor, Operation::Add] {
            let small = bench.cost(operation, Numerals::Church, 1_000, Budget::default());
            let large = bench.cost(operation, Numerals::Church, 2_000, Budget::default());
            assert_eq!(small.machine.beta_steps, large.machine.beta_steps, "{operation}");
            assert!(small.machine.beta_steps <= 10, "{operation}");
            let instructions = ratio(large.machine.instructions, small.machine.instructions);
            assert!((1.9..=2.1).contains(&instructions), "{operation}: {instructions}");
            // The work is the size of the result.
            assert!(small.machine.instructions >= small.result.tree_nodes, "{operation}");
            assert!(small.machine.instructions <= 2 * small.result.tree_nodes, "{operation}");
        }
    }

    #[test]
    fn church_predecessor_and_multiplication_take_linear_beta_steps() {
        let mut bench = Bench::new();
        let predecessor = [500, 1_000]
            .map(|number| bench.beta_steps(Operation::Predecessor, Numerals::Church, number));
        let growth = ratio(predecessor[1], predecessor[0]);
        assert!((1.9..=2.1).contains(&growth), "predecessor: {growth}");
        assert!(predecessor[1] >= 1_000, "at least a beta-step per unit");

        let multiply =
            [64, 128].map(|number| bench.machine(Operation::Multiply, Numerals::Church, number));
        let growth = ratio(multiply[1].beta_steps, multiply[0].beta_steps);
        assert!((1.8..=2.1).contains(&growth), "multiplication, beta-steps: {growth}");
        // … but the product has to be written down, one node at a time.
        let growth = ratio(multiply[1].instructions, multiply[0].instructions);
        assert!((3.8..=4.2).contains(&growth), "multiplication, instructions: {growth}");
    }

    #[test]
    fn church_comparison_is_quadratic() {
        let mut bench = Bench::new();
        for operation in [Operation::Compare, Operation::Equal] {
            let costs =
                [32, 64].map(|number| bench.beta_steps(operation, Numerals::Church, number));
            let growth = ratio(costs[1], costs[0]);
            assert!((3.5..=4.5).contains(&growth), "{operation}: {growth}");
        }
    }
}

mod church_against_binary {
    use super::*;

    #[test]
    fn binary_comparison_is_cheaper_for_every_number() {
        let mut bench = Bench::new();
        for operation in [Operation::Compare, Operation::Equal] {
            let found = bench.crossover(operation, 63);
            assert_eq!(found.beta_steps, BinaryWins::From(0), "{operation}");
            assert_eq!(found.instructions, BinaryWins::From(0), "{operation}");
            assert_eq!(found.checked_up_to, 63);
        }
        // And by a wide margin soon: three orders of magnitude at 255.
        let church = bench.beta_steps(Operation::Compare, Numerals::Church, 255);
        let binary = bench.beta_steps(Operation::Compare, Numerals::Binary, 255);
        assert!(church > 1_000 * binary, "church {church}, binary {binary}");
    }

    #[test]
    fn the_binary_predecessor_is_cheaper_from_a_few_dozen_on() {
        let mut bench = Bench::new();
        let found = bench.crossover(Operation::Predecessor, 1_023);
        let BinaryWins::From(beta_steps) = found.beta_steps else {
            panic!("no crossover in beta-steps: {found}");
        };
        let BinaryWins::From(instructions) = found.instructions else {
            panic!("no crossover in instructions: {found}");
        };
        assert!((2..=32).contains(&beta_steps), "{found}");
        assert!((2..=32).contains(&instructions), "{found}");
    }

    #[test]
    fn church_successor_and_addition_keep_fewer_beta_steps_but_lose_on_instructions() {
        let mut bench = Bench::new();
        for operation in [Operation::Successor, Operation::Add] {
            let found = bench.crossover(operation, 1_023);
            assert_eq!(found.beta_steps, BinaryWins::NotYet, "{found}");
            let BinaryWins::From(instructions) = found.instructions else {
                panic!("no crossover in instructions: {found}");
            };
            assert!((8..=128).contains(&instructions), "{found}");
        }
    }

    #[test]
    fn binary_multiplication_takes_fewer_instructions_from_two_digits_on() {
        let mut bench = Bench::new();
        let found = bench.crossover(Operation::Multiply, 255);
        let BinaryWins::From(instructions) = found.instructions else {
            panic!("no crossover in instructions: {found}");
        };
        assert!((4..=32).contains(&instructions), "{found}");
        // Counted in beta-steps the Church numerals are still ahead here.
        assert_eq!(found.beta_steps, BinaryWins::NotYet, "{found}");
    }

    #[test]
    fn a_search_that_ends_on_a_power_of_two_reports_a_win_there_as_a_crossover() {
        // The caveat in the documentation of `crossover`: 256 × 256 is
        // nearly free in binary, 255 × 255 is not.
        let mut bench = Bench::new();
        let found = bench.crossover(Operation::Multiply, 256);
        assert_eq!(found.beta_steps, BinaryWins::From(256), "{found}");
        assert_eq!(
            found.to_string(),
            "`n × n`, checked to n = 256: binary takes fewer beta-steps from n = 256 on, fewer \
             instructions from n = 16 on"
        );
    }

    #[test]
    fn a_crossover_search_fails_when_a_measurement_runs_out_of_fuel() {
        let mut bench = Bench::new();
        let fuel = Fuel::steps(500);
        let error = crossover(&mut bench.library, &bench.components, Operation::Compare, 63, fuel);
        assert_eq!(error, Err(CostError::OutOfFuel { fuel }));
    }

    #[test]
    fn binary_multiplication_takes_fewer_beta_steps_from_a_few_thousand_on() {
        let mut bench = Bench::new();
        // Church multiplication takes a beta-step per unit and four more.
        for number in [2, 3, 10, 100, 500, 1_000] {
            let church = bench.beta_steps(Operation::Multiply, Numerals::Church, number);
            assert_eq!(church, number + 4, "church {number} × {number}");
        }
        // At 1023 that is still fewer than the binary numerals need …
        let binary = bench.beta_steps(Operation::Multiply, Numerals::Binary, 1_023);
        assert!(binary > 1_023 + 4, "binary 1023 × 1023 takes {binary}");
        // … and from 2048 on it is more, for every number and not only for
        // the convenient ones. (The measured crossover is 1536.)
        for number in 2_048..=4_096 {
            let binary = bench.beta_steps(Operation::Multiply, Numerals::Binary, number);
            assert!(binary < number + 4, "binary {number} × {number} takes {binary}");
        }
    }

    #[test]
    fn the_binary_factorial_is_cheaper_from_three_or_four_on() {
        let mut bench = Bench::new();
        let found = bench.crossover(Operation::Factorial, 6);
        let BinaryWins::From(beta_steps) = found.beta_steps else {
            panic!("no crossover in beta-steps: {found}");
        };
        let BinaryWins::From(instructions) = found.instructions else {
            panic!("no crossover in instructions: {found}");
        };
        assert!(beta_steps <= 4 && instructions <= 4, "{found}");
        // 6! in binary costs less than a hundredth of 6! in unary.
        let church = bench.beta_steps(Operation::Factorial, Numerals::Church, 6);
        let binary = bench.beta_steps(Operation::Factorial, Numerals::Binary, 6);
        assert!(church > 50 * binary, "church {church}, binary {binary}");
        // 20!, a number of 62 bits, stays within a few thousand beta-steps.
        let twenty = bench.beta_steps(Operation::Factorial, Numerals::Binary, 20);
        assert!(twenty < 50_000, "{twenty}");
    }

    #[test]
    fn the_binary_dot_product_takes_fewer_instructions_from_two_digits_on() {
        let mut bench = Bench::new();
        let found = bench.crossover(Operation::DotProduct, 63);
        let BinaryWins::From(instructions) = found.instructions else {
            panic!("no crossover in instructions: {found}");
        };
        assert!((4..=32).contains(&instructions), "{found}");
        assert_eq!(found.beta_steps, BinaryWins::NotYet, "{found}");
        // Church: four products of n + 4 beta-steps each and a constant.
        let church = [50, 100]
            .map(|number| bench.beta_steps(Operation::DotProduct, Numerals::Church, number));
        assert_eq!(church[1] - church[0], 4 * 50);
        // At 4095 that would be more than 16 000; binary takes fewer.
        let binary = bench.beta_steps(Operation::DotProduct, Numerals::Binary, 4_095);
        assert!(binary < 4 * 4_095, "{binary}");
    }
}

mod sharing {
    use super::*;

    #[test]
    fn the_machine_takes_the_normal_order_steps_where_nothing_is_duplicated() {
        let mut bench = Bench::new();
        for (operation, numerals, number) in [
            (Operation::Successor, Numerals::Church, 40),
            (Operation::Successor, Numerals::Binary, 255),
            (Operation::Predecessor, Numerals::Binary, 256),
            (Operation::Add, Numerals::Binary, 255),
            (Operation::Compare, Numerals::Binary, 255),
        ] {
            let cost = bench.cost(operation, numerals, number, Budget::default());
            let normal_order = cost.normal_order.expect("the workload is small");
            assert_eq!(
                cost.machine.beta_steps, normal_order.beta_steps,
                "{operation} on {numerals}"
            );
        }
    }

    #[test]
    fn the_machine_takes_far_fewer_steps_where_results_are_used_again() {
        let mut bench = Bench::new();
        let cost = bench.cost(Operation::Factorial, Numerals::Binary, 3, Budget::default());
        let normal_order = cost.normal_order.expect("the workload is small");
        assert!(
            normal_order.beta_steps > 10 * cost.machine.beta_steps,
            "normal order {}, machine {}",
            normal_order.beta_steps,
            cost.machine.beta_steps
        );
        let cost = bench.cost(Operation::Multiply, Numerals::Binary, 255, Budget::default());
        let normal_order = cost.normal_order.expect("the workload is small");
        assert!(normal_order.beta_steps > cost.machine.beta_steps * 3 / 2);
        assert!(normal_order.substitutions >= normal_order.beta_steps);
    }
}

mod measuring {
    use super::*;

    fn library_with(source: &str) -> (Library, lambda_term::TermId) {
        let mut library = Library::new();
        let term = library.parse(source).expect("the test term parses");
        (library, term)
    }

    #[test]
    fn a_cost_reports_the_term_both_engines_and_the_result() {
        // (λn f x. f (n f x)) (λf x. f x): the successor of one.
        let (library, term) = library_with("(λn f x. f (n f x)) (λf x. f x)");
        let cost = measure(library.store(), term, Budget::default()).unwrap();
        assert_eq!(cost.term, measure_term(library.store(), term));
        assert_eq!(cost.machine.beta_steps, 3);
        assert!(cost.machine.instructions > cost.machine.beta_steps);
        let normal_order = cost.normal_order.expect("three steps fit any budget");
        assert_eq!((normal_order.beta_steps, normal_order.substitutions), (3, 3));
        assert!(normal_order.nodes_created > 0);
        // λf x. f (f x) has seven nodes.
        assert_eq!(cost.result.tree_nodes, 7);
    }

    #[test]
    fn measuring_leaves_the_store_as_it_was() {
        let mut bench = Bench::new();
        let term =
            Operation::Multiply.term(Numerals::Binary, 77, &mut bench.library, &bench.components);
        let nodes = bench.library.store().len();
        let cost = measure(bench.library.store(), term, Budget::default()).unwrap();
        assert!(cost.machine.beta_steps > 100);
        assert_eq!(bench.library.store().len(), nodes);
    }

    #[test]
    fn a_normal_form_costs_nothing() {
        let (library, term) = library_with("λf x. f (f x)");
        let cost = measure(library.store(), term, Budget::default()).unwrap();
        assert_eq!(cost.machine.beta_steps, 0);
        assert_eq!(cost.normal_order.map(|metrics| metrics.beta_steps), Some(0));
        assert_eq!(cost.result, cost.term);
    }

    #[test]
    fn a_term_without_a_normal_form_exhausts_the_budget_of_the_machine() {
        let (library, omega) = library_with("(λx. x x) (λx. x x)");
        let budget = Budget { machine: Fuel::steps(300), ..Budget::default() };
        let error = measure(library.store(), omega, budget).unwrap_err();
        assert_eq!(error, CostError::OutOfFuel { fuel: Fuel::steps(300) });
        assert_eq!(error.to_string(), "no normal form within 300 beta-steps");
        // Without the stepper as well.
        let budget = Budget::machine_only(Fuel::steps(300));
        assert_eq!(measure(library.store(), omega, budget), Err(error));
    }

    #[test]
    fn the_budget_of_the_machine_is_exact() {
        let (library, term) = library_with("(λn f x. f (n f x)) (λf x. f x)");
        assert!(measure(library.store(), term, Budget::machine_only(Fuel::steps(3))).is_ok());
        assert_eq!(
            measure(library.store(), term, Budget::machine_only(Fuel::steps(2))),
            Err(CostError::OutOfFuel { fuel: Fuel::steps(2) })
        );
    }

    #[test]
    fn a_workload_beyond_the_budget_of_the_stepper_is_measured_on_the_machine_alone() {
        let mut bench = Bench::new();
        let machine = Fuel::steps(100_000);
        let generous =
            Budget { machine, normal_order: Fuel::steps(5_000), normal_order_nodes: 100_000 };
        let full = bench.cost(Operation::Compare, Numerals::Church, 12, generous);
        let steps = full.normal_order.expect("the budget is generous").beta_steps;
        assert!(steps > 100);

        // Exactly enough steps, and one too few.
        let exact = Budget { normal_order: Fuel::steps(steps), ..generous };
        assert_eq!(bench.cost(Operation::Compare, Numerals::Church, 12, exact), full);
        let short = Budget { normal_order: Fuel::steps(steps - 1), ..generous };
        let partial = bench.cost(Operation::Compare, Numerals::Church, 12, short);
        assert_eq!(partial.normal_order, None);
        assert_eq!(partial.machine, full.machine);
        assert_eq!(partial.result, full.result);

        // Enough steps, but too little room for the intermediate terms.
        let cramped = Budget { normal_order_nodes: 10, ..generous };
        assert_eq!(
            bench.cost(Operation::Compare, Numerals::Church, 12, cramped).normal_order,
            None
        );

        // No stepper at all.
        let skipped =
            bench.cost(Operation::Compare, Numerals::Church, 12, Budget::machine_only(machine));
        assert_eq!(skipped.normal_order, None);
        assert_eq!(skipped.machine, full.machine);
    }

    #[test]
    fn the_default_budget_lets_the_machine_go_much_further_than_the_stepper() {
        let budget = Budget::default();
        assert!(budget.machine.get() >= 100 * budget.normal_order.get());
        assert!(budget.normal_order_nodes > 0);
        assert_eq!(Budget::machine_only(Fuel::steps(9)).normal_order, Fuel::steps(0));
        assert_eq!(
            CostError::EnginesDisagree.to_string(),
            "the machine and the stepper reached different normal forms"
        );
    }
}

mod workloads {
    use super::*;

    /// Reduces a workload and decodes its result as a `T`.
    fn result<T: Encoding>(
        bench: &mut Bench,
        operation: Operation,
        numerals: Numerals,
        number: u64,
    ) -> T::Value {
        let term = operation.term(numerals, number, &mut bench.library, &bench.components);
        assert!(bench.library.store().is_closed(term));
        let normalized = bench.library.normalize(term, Fuel::steps(1_000_000)).unwrap();
        T::decode(bench.library.store(), normalized.term)
            .unwrap_or_else(|error| panic!("{operation} on {numerals} {number}: {error}"))
    }

    #[test]
    fn every_workload_computes_what_its_formula_says() {
        let mut bench = Bench::new();
        for number in [0_u64, 1, 2, 5] {
            let factorial: u64 = (1..=number).product();
            for (operation, expected) in [
                (Operation::Successor, number + 1),
                (Operation::Predecessor, number.saturating_sub(1)),
                (Operation::Add, number + number),
                (Operation::Multiply, number * number),
                (Operation::Factorial, factorial),
                (Operation::DotProduct, 4 * number * number),
            ] {
                let church = result::<Church>(&mut bench, operation, Numerals::Church, number);
                let binary = result::<Binary>(&mut bench, operation, Numerals::Binary, number);
                assert_eq!((church, binary), (expected, expected), "{operation} at {number}");
            }
            for numerals in Numerals::ALL {
                let comparison =
                    result::<Comparison>(&mut bench, Operation::Compare, numerals, number);
                assert_eq!(comparison, Ordering::Equal);
                assert!(result::<Boolean>(&mut bench, Operation::Equal, numerals, number));
            }
        }
    }

    #[test]
    fn every_operation_has_its_own_formula() {
        let formulas: std::collections::HashSet<&str> =
            Operation::ALL.iter().map(|operation| operation.formula()).collect();
        assert_eq!(formulas.len(), Operation::ALL.len());
        assert_eq!(Operation::Multiply.formula(), "n × n");
        assert_eq!(
            Operation::DotProduct.formula().matches('n').count(),
            2 * Operation::VECTOR_LENGTH
        );
        assert_eq!(Numerals::ALL.map(Numerals::name), ["church", "binary"]);
        assert_eq!(Numerals::Binary.to_string(), "binary");
    }

    #[test]
    fn operations_and_numerals_are_read_back_from_their_names() {
        for operation in Operation::ALL {
            assert_eq!(operation.to_string(), operation.name());
            assert_eq!(operation.name().parse(), Ok(operation));
        }
        for numerals in Numerals::ALL {
            assert_eq!(numerals.to_string().parse(), Ok(numerals));
        }
        assert_eq!("dot-product".parse(), Ok(Operation::DotProduct));
    }

    #[test]
    fn an_unknown_name_is_reported_with_the_names_that_exist() {
        let error = "ternary".parse::<Numerals>().unwrap_err();
        assert_eq!(
            error,
            UnknownName {
                kind: "kind of numeral",
                name: "ternary".into(),
                known: vec!["church", "binary"],
            }
        );
        assert_eq!(
            error.to_string(),
            "there is no kind of numeral called `ternary`; the names are church, binary"
        );
        let error = "Add".parse::<Operation>().unwrap_err();
        assert_eq!((error.kind, error.name.as_str(), error.known.len()), ("operation", "Add", 8));
        // The formula is for reading, not for parsing.
        assert!("n + 1".parse::<Operation>().is_err());
    }
}

mod table {
    use super::*;

    #[test]
    fn the_table_in_the_documentation_is_the_one_that_is_measured() {
        let mut bench = Bench::new();
        let table = CostTable::standard(&mut bench.library, &bench.components).unwrap();
        let documented = include_str!("table.md");
        assert!(
            table.to_string() == documented,
            "the measured costs differ from src/cost/table.md. If the change is intended, \
             regenerate the file and update the numbers quoted in src/cost/mod.rs:\n\n    \
             cargo run -p lambda-library --example cost_table > crates/library/src/cost/table.md\n\n\
             measured now:\n{table}"
        );
    }

    #[test]
    fn the_table_has_a_church_row_for_every_number_church_numerals_can_afford() {
        for operation in Operation::ALL {
            let church = operation.table_numbers(Numerals::Church);
            let binary = operation.table_numbers(Numerals::Binary);
            assert!(binary.len() > church.len(), "{operation}: binary numerals go further");
            assert_eq!(binary[..church.len()], *church, "{operation}: the rows can be compared");
            assert!(binary.is_sorted(), "{operation}");
            assert!((operation.crossover_limit() + 1).is_power_of_two(), "{operation}");
        }
    }

    #[test]
    fn the_table_is_markdown_with_a_row_per_measurement() {
        let row = |operation, number, numerals, cost| Row { operation, number, numerals, cost };
        let mut bench = Bench::new();
        let cheap = bench.cost(Operation::Successor, Numerals::Church, 2, Budget::default());
        let skipped = bench.cost(
            Operation::Add,
            Numerals::Binary,
            3,
            Budget::machine_only(Fuel::steps(1_000)),
        );
        let table = CostTable {
            rows: vec![
                row(Operation::Successor, 2, Numerals::Church, cheap),
                row(Operation::Add, 3, Numerals::Binary, skipped),
            ],
        };
        assert_eq!(
            table.to_string(),
            "\
| operation |  n | numerals | machine β | instructions | thunks | normal-order β | substitutions | result nodes |
| :-------- | -: | :------- | --------: | -----------: | -----: | -------------: | ------------: | -----------: |
| n + 1     |  2 | church   |         3 |           15 |      3 |              3 |             4 |            9 |
| n + n     |  3 | binary   |        50 |          127 |     17 |              - |             - |           19 |
"
        );
        let empty = CostTable { rows: vec![] };
        assert_eq!(empty.to_string().lines().count(), 2, "the headings and the rule");
    }
}
