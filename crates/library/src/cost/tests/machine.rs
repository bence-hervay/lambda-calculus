//! Exact numbers of the machine as it is. See the [module](super): these
//! are regenerated, with the reason stated in the commit, when the machine
//! changes what it shares or what it counts.

use lambda_reduce::StepperMetrics;
use lambda_term::analysis::Measurements;

use super::*;

/// The message of every test in this file that fails.
const HOW_TO_UPDATE: &str = "These are exact counts of the machine. If the machine was changed \
    on purpose (it shares more, or counts differently), update them and say why in the commit \
    message; the laws in `cost/tests/laws.rs` and the normal-order numbers must still hold \
    untouched.";

#[test]
fn machine_costs_match_the_documented_table() {
    let table = standard_table();
    let documented = include_str!("../table.md");
    assert!(
        table.documented(CostColumns::Machine) == documented,
        "the machine's costs differ from src/cost/table.md. {HOW_TO_UPDATE} Regenerate the \
         table with\n\n    cargo run -p lambda-library --example cost_table > \
         crates/library/src/cost/table.md\n\nmeasured now:\n{}",
        table.documented(CostColumns::Machine)
    );
}

#[test]
fn the_documented_table_names_the_options_of_the_machine() {
    let conditions = CostTable::standard_conditions(CostColumns::Machine);
    assert_eq!(
        conditions,
        "The machine ran with closed subterms shared, and garbage collected from 1048576 objects \
         on, then whenever the heap has grown 3-fold, and the young objects, those made since the \
         last collection, collected alone whenever there are 262144 of them."
    );
    assert!(include_str!("../table.md").starts_with(&conditions));
    assert_eq!(CostTable::OPTIONS.machine, lambda_reduce::MachineOptions::DEFAULT);
}

/// The numbers the documentation of the module quotes in its prose.
#[test]
fn the_numbers_quoted_in_the_documentation_are_measured() {
    let mut bench = Bench::new();
    // "From one on, the successor takes 3 beta-steps and addition 6,
    // whatever the number, but 2n + 11 and 4n + 16 instructions."
    for number in [1, 2, 15, 255, 1_000] {
        let successor = bench.machine(Operation::Successor, Numerals::Church, number);
        assert_eq!(
            (successor.beta_steps, successor.instructions),
            (3, 2 * number + 11),
            "church {number} + 1. {HOW_TO_UPDATE}"
        );
        let add = bench.machine(Operation::Add, Numerals::Church, number);
        assert_eq!(
            (add.beta_steps, add.instructions),
            (6, 4 * number + 16),
            "church {number} + {number}. {HOW_TO_UPDATE}"
        );
    }
    // "Multiplication takes n + 4 beta-steps"; "the predecessor takes
    // 2n + 5"; "comparison … takes 8n + 20".
    for number in [1, 2, 3, 10, 100, 500] {
        let multiply = bench.beta_steps(Operation::Multiply, Numerals::Church, number);
        assert_eq!(multiply, number + 4, "church {number} × {number}. {HOW_TO_UPDATE}");
        let predecessor = bench.beta_steps(Operation::Predecessor, Numerals::Church, number);
        assert_eq!(predecessor, 2 * number + 5, "church {number} - 1. {HOW_TO_UPDATE}");
        let compare = bench.beta_steps(Operation::Compare, Numerals::Church, number);
        assert_eq!(compare, 8 * number + 20, "church compare {number} {number}. {HOW_TO_UPDATE}");
    }
    // "The successor and the predecessor take 8 beta-steps per bit,
    // comparison 13 and addition 11."
    for (operation, per_bit) in [
        (Operation::Successor, 8),
        (Operation::Predecessor, 8),
        (Operation::Compare, 13),
        (Operation::Add, 11),
    ] {
        let costs = [16, 32]
            .map(|bits| bench.beta_steps(operation, Numerals::Binary, hardest(operation, bits)));
        assert_eq!(costs[1] - costs[0], 16 * per_bit, "binary {operation}. {HOW_TO_UPDATE}");
    }
    // "The dot product of Church numerals: four products and a constant."
    let church =
        [50, 100].map(|number| bench.beta_steps(Operation::DotProduct, Numerals::Church, number));
    assert_eq!(church[1] - church[0], 4 * 50, "{HOW_TO_UPDATE}");
}

#[test]
fn the_machine_takes_the_normal_order_steps_where_nothing_is_duplicated() {
    let mut bench = Bench::new();
    for (operation, numerals, number) in [
        (Operation::Successor, Numerals::Church, 40),
        (Operation::Successor, Numerals::Binary, 255),
        (Operation::Predecessor, Numerals::Binary, 256),
        (Operation::Add, Numerals::Binary, 255),
        (Operation::Compare, Numerals::Binary, 255),
        // A run of ones is one subtraction and one addition, and the
        // multiplier hands every number to one of them only.
        (Operation::Multiply, Numerals::Binary, 255),
    ] {
        let cost = bench.both(operation, numerals, number);
        let normal_order = cost.normal_order.measured().expect("the workload is small");
        assert_eq!(
            cost.machine.beta_steps, normal_order.beta_steps,
            "{operation} on {numerals}. {HOW_TO_UPDATE}"
        );
    }
}

/// The crossovers the documentation of the module lists, where a search
/// finds them within a few seconds.
#[test]
fn the_crossovers_quoted_in_the_documentation_are_found() {
    let mut bench = Bench::new();
    for (operation, limit, beta_steps, instructions) in [
        (Operation::Successor, 1_023, BinaryWins::NotYet, BinaryWins::From(64)),
        (Operation::Predecessor, 1_023, BinaryWins::From(17), BinaryWins::From(9)),
        (Operation::Add, 1_023, BinaryWins::NotYet, BinaryWins::From(49)),
        (Operation::Multiply, 255, BinaryWins::NotYet, BinaryWins::From(14)),
        (Operation::Compare, 63, BinaryWins::From(3), BinaryWins::From(3)),
        (Operation::Equal, 63, BinaryWins::From(0), BinaryWins::From(0)),
        (Operation::Factorial, 6, BinaryWins::From(3), BinaryWins::From(3)),
        (Operation::DotProduct, 63, BinaryWins::NotYet, BinaryWins::From(15)),
    ] {
        let found = bench.crossover(operation, limit);
        assert_eq!(
            (found.beta_steps, found.instructions),
            (beta_steps, instructions),
            "{found}. {HOW_TO_UPDATE}"
        );
    }
}

/// The table printed for hand-made rows: the layout, not the numbers.
#[test]
fn the_table_is_markdown_with_a_row_per_measurement() {
    let size = |tree_nodes| Measurements {
        distinct_nodes: 0,
        tree_nodes,
        variable_occurrences: 0,
        height: 0,
    };
    let machine = |beta_steps, instructions, thunks_created| MachineMetrics {
        beta_steps,
        instructions,
        thunks_created,
        ..MachineMetrics::default()
    };
    let stepped = StepperMetrics { beta_steps: 3, substitutions: 4, nodes_created: 12 };
    let table = CostTable {
        rows: vec![
            Row {
                operation: Operation::Successor,
                number: 2,
                numerals: Numerals::Church,
                measurement: Measurement {
                    term: size(14),
                    machine: machine(3, 15, 3),
                    normal_order: NormalOrderCost::Measured(stepped),
                    result: size(9),
                },
            },
            Row {
                operation: Operation::Add,
                number: 3,
                numerals: Numerals::Binary,
                measurement: Measurement {
                    term: size(1_000),
                    machine: machine(50, 127, 17),
                    normal_order: NormalOrderCost::Skipped,
                    result: size(19),
                },
            },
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
    assert_eq!(table.to_string(), table.markdown(CostColumns::All).to_string());
    assert_eq!(
        table.markdown(CostColumns::Machine).to_string(),
        "\
| operation |  n | numerals | machine β | instructions | thunks |
| :-------- | -: | :------- | --------: | -----------: | -----: |
| n + 1     |  2 | church   |         3 |           15 |      3 |
| n + n     |  3 | binary   |        50 |          127 |     17 |
"
    );
    assert_eq!(
        table.markdown(CostColumns::NormalOrder).to_string(),
        "\
| operation |  n | numerals | normal-order β | substitutions | result nodes |
| :-------- | -: | :------- | -------------: | ------------: | -----------: |
| n + 1     |  2 | church   |              3 |             4 |            9 |
| n + n     |  3 | binary   |              - |             - |           19 |
"
    );
    let empty = CostTable { rows: vec![] };
    assert_eq!(empty.to_string().lines().count(), 2, "the headings and the rule");
    // The text the crate keeps is the conditions, a blank line and the
    // table.
    let documented = table.documented(CostColumns::NormalOrder);
    let (conditions, printed) = documented.split_once("\n\n").expect("two paragraphs");
    assert_eq!(conditions, CostTable::standard_conditions(CostColumns::NormalOrder));
    assert_eq!(printed, table.markdown(CostColumns::NormalOrder).to_string());
}

#[test]
fn the_columns_of_a_printed_table_are_chosen_by_name() {
    assert_eq!(CostColumns::ALL.map(CostColumns::name), ["all", "machine", "normal-order"]);
    assert_eq!("normal-order".parse(), Ok(CostColumns::NormalOrder));
    assert_eq!(
        "stepper".parse::<CostColumns>().unwrap_err().to_string(),
        "unknown set of columns \"stepper\": expected all, machine or normal-order"
    );
    assert_eq!(
        CostTable::standard_conditions(CostColumns::NormalOrder),
        "Normal order was measured at the smaller numbers only, where it finishes within 20000 \
         beta-steps; a dash stands where it was not asked."
    );
    assert_eq!(
        CostTable::standard_conditions(CostColumns::All),
        format!(
            "{} {}",
            CostTable::standard_conditions(CostColumns::Machine),
            CostTable::standard_conditions(CostColumns::NormalOrder)
        )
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
fn normal_order_is_measured_at_the_first_numbers_of_every_row_and_only_there() {
    for operation in Operation::ALL {
        for numerals in Numerals::ALL {
            let all = operation.table_numbers(numerals);
            let stepped = operation.stepped_numbers(numerals);
            assert!(!stepped.is_empty(), "{operation} on {numerals}");
            assert_eq!(all[..stepped.len()], *stepped, "{operation} on {numerals}: a prefix");
        }
    }
    for row in &standard_table().rows {
        let asked = row.operation.stepped_numbers(row.numerals).contains(&row.number);
        assert_eq!(
            row.measurement.normal_order.measured().is_some(),
            asked,
            "{} on {} {}: asked and not finished within the limits of the table, or measured \
             without being asked",
            row.operation,
            row.numerals,
            row.number
        );
    }
}
