//! Laws: how costs grow and compare. See the [module](super) for what sets
//! these tests apart: they are never adjusted to a change of the machine.

use super::*;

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
        // Alternating bits are the most digits a number can have, half its
        // bits, and every digit costs an addition of the whole number.
        let alternating = |bits: u32| 0xAAAA_AAAA_u64 >> (32 - bits);
        let mut bench = Bench::new();
        let costs: Vec<MachineMetrics> = [8, 16, 32]
            .map(|bits| bench.machine(Operation::Multiply, Numerals::Binary, alternating(bits)))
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
    fn squaring_all_ones_only_doubles_when_the_bits_double() {
        // A run of ones is a subtraction and an addition, whatever its
        // length.
        let mut bench = Bench::new();
        let costs: Vec<u64> = [8, 16, 32]
            .map(|bits| bench.beta_steps(Operation::Multiply, Numerals::Binary, (1 << bits) - 1))
            .to_vec();
        for pair in costs.windows(2) {
            let beta_steps = ratio(pair[1], pair[0]);
            assert!((1.7..=2.2).contains(&beta_steps), "{beta_steps} in beta-steps");
        }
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
        // Squaring costs an addition or a subtraction per signed digit: a
        // power of two has one, and alternating bits have sixteen.
        let sparse = bench.beta_steps(Operation::Multiply, Numerals::Binary, 1 << 31);
        let dense = bench.beta_steps(Operation::Multiply, Numerals::Binary, 0xAAAA_AAAA);
        assert!(dense > 5 * sparse, "{dense} and {sparse}");
    }

    #[test]
    fn church_successor_and_addition_take_constant_beta_steps_and_linear_instructions() {
        let mut bench = Bench::new();
        for operation in [Operation::Successor, Operation::Add] {
            let small = bench.both(operation, Numerals::Church, 1_000);
            let large = bench.both(operation, Numerals::Church, 2_000);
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
    fn church_comparison_is_linear() {
        // The numerals race each other; through a subtraction it was
        // quadratic.
        let mut bench = Bench::new();
        for operation in [Operation::Compare, Operation::Equal] {
            let costs =
                [256, 512].map(|number| bench.beta_steps(operation, Numerals::Church, number));
            let growth = ratio(costs[1], costs[0]);
            assert!((1.9..=2.1).contains(&growth), "{operation}: {growth}");
        }
    }
}

mod church_against_binary {
    use super::*;

    #[test]
    fn binary_comparison_is_cheaper_from_a_few_units_on() {
        let mut bench = Bench::new();
        for operation in [Operation::Compare, Operation::Equal] {
            let found = bench.crossover(operation, 63);
            assert!(matches!(found.beta_steps, BinaryWins::From(0..=4)), "{operation}: {found}");
            assert!(matches!(found.instructions, BinaryWins::From(0..=4)), "{operation}: {found}");
            assert_eq!(found.checked_up_to, 63);
        }
        // And by an order of magnitude at 255, where a race of 255 steps
        // meets a walk of 8 bits.
        let church = bench.beta_steps(Operation::Compare, Numerals::Church, 255);
        let binary = bench.beta_steps(Operation::Compare, Numerals::Binary, 255);
        assert!(church > 10 * binary, "church {church}, binary {binary}");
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
        assert_eq!(bench.crossover(Operation::Multiply, 255).beta_steps, BinaryWins::NotYet);
        let found = bench.crossover(Operation::Multiply, 256);
        assert_eq!(found.beta_steps, BinaryWins::From(256), "{found}");
        assert!(found.to_string().starts_with(
            "`n × n`, checked to n = 256: binary takes fewer beta-steps from n = 256 on, fewer \
             instructions from n = "
        ));
    }

    #[test]
    fn a_crossover_search_fails_when_a_measurement_runs_out_of_fuel() {
        let mut bench = Bench::new();
        let fuel = Fuel::steps(500);
        let error = crossover(&mut bench.library, &bench.components, Operation::Compare, 63, fuel);
        assert_eq!(error, Err(CostError::OutOfFuel { fuel }));
    }

    #[test]
    fn binary_multiplication_takes_fewer_beta_steps_from_about_a_thousand_on() {
        let mut bench = Bench::new();
        // Church multiplication takes at least a beta-step per unit: it applies
        // one numeral once for every unit of the other.
        for number in [2, 3, 10, 100, 500, 1_000] {
            let church = bench.beta_steps(Operation::Multiply, Numerals::Church, number);
            assert!(church >= number, "church {number} × {number} takes {church}");
        }
        // At 725 that is still no more than the binary numerals need …
        let church = bench.beta_steps(Operation::Multiply, Numerals::Church, 725);
        let binary = bench.beta_steps(Operation::Multiply, Numerals::Binary, 725);
        assert!(binary >= church, "binary 725 × 725 takes {binary}, church {church}");
        // … and from 1024 on binary takes fewer than a step per unit, for
        // every number and not only for the convenient ones.
        for number in 1_024..=4_096 {
            let binary = bench.beta_steps(Operation::Multiply, Numerals::Binary, number);
            assert!(binary < number, "binary {number} × {number} takes {binary}");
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
        // Church: four products, each at least a beta-step per unit.
        let church = [50, 100]
            .map(|number| bench.beta_steps(Operation::DotProduct, Numerals::Church, number));
        assert!(church[1] - church[0] >= 4 * 50, "{church:?}");
        // At 4095 that is more than 16 000; binary takes fewer.
        let binary = bench.beta_steps(Operation::DotProduct, Numerals::Binary, 4_095);
        assert!(binary < 4 * 4_095, "{binary}");
    }
}

mod sharing {
    use super::*;

    #[test]
    fn the_machine_never_takes_more_beta_steps_than_normal_order() {
        // Sharing can only save steps. Every row of the standard table
        // that normal order finished is a witness.
        let mut compared = 0;
        for row in &standard_table().rows {
            if let Some(normal_order) = row.measurement.normal_order.measured() {
                assert!(
                    row.measurement.machine.beta_steps <= normal_order.beta_steps,
                    "{} on {} {}: the machine takes {}, normal order {}",
                    row.operation,
                    row.numerals,
                    row.number,
                    row.measurement.machine.beta_steps,
                    normal_order.beta_steps
                );
                compared += 1;
            }
        }
        assert!(compared >= 20, "only {compared} rows have normal-order numbers");
    }

    #[test]
    fn the_machine_takes_far_fewer_steps_where_results_are_used_again() {
        let mut bench = Bench::new();
        let cost = bench.both(Operation::Factorial, Numerals::Binary, 5);
        let normal_order = cost.normal_order.measured().expect("the workload is small");
        assert!(
            normal_order.beta_steps > 10 * cost.machine.beta_steps,
            "normal order {}, machine {}",
            normal_order.beta_steps,
            cost.machine.beta_steps
        );
    }

    #[test]
    fn a_machine_that_does_not_share_closed_subterms_never_takes_fewer_steps() {
        let mut bench = Bench::new();
        let unshared = MeasureOptions {
            machine: lambda_reduce::MachineOptions {
                share_closed_subterms: false,
                ..MeasureOptions::DEFAULT.machine
            },
            normal_order: NormalOrder::Skipped,
        };
        for (operation, numerals, number) in [
            (Operation::Multiply, Numerals::Binary, 255),
            (Operation::Factorial, Numerals::Binary, 5),
            (Operation::DotProduct, Numerals::Binary, 15),
            (Operation::Compare, Numerals::Church, 15),
        ] {
            let shared = bench.machine(operation, numerals, number);
            let copied = bench.measure(operation, numerals, number, Bench::FUEL, unshared);
            assert!(
                copied.machine.beta_steps >= shared.beta_steps,
                "{operation} on {numerals} {number}: {} unshared, {} shared",
                copied.machine.beta_steps,
                shared.beta_steps
            );
            assert_eq!(copied.result, bench.both(operation, numerals, number).result);
        }
    }
}
