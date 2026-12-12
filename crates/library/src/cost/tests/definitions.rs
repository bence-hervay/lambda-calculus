//! Numbers that follow from the terms alone. See the [module](super): they
//! move when a definition changes, and never because the machine did.

use super::*;

/// What normal order does with a term, and how large its normal form is,
/// is decided by the term. The machine can learn to share more or count
/// differently without moving one cell of this table.
#[test]
fn normal_order_costs_are_pinned() {
    let table = standard_table();
    let documented = include_str!("../normal_order.md");
    assert!(
        table.documented(CostColumns::NormalOrder) == documented,
        "what normal order does differs from src/cost/normal_order.md. These numbers depend on \
         the definitions of the components and on the numbers the table measures, and on \
         nothing else: a change to an engine cannot move them, and if only an engine changed, \
         it is now wrong. If a definition was changed on purpose, regenerate the file:\n\n    cargo run -p lambda-library --example \
         cost_table normal-order > crates/library/src/cost/normal_order.md\n\nmeasured now:\n{}",
        table.documented(CostColumns::NormalOrder)
    );
}

#[test]
fn the_result_of_a_church_operation_has_the_size_its_number_gives_it() {
    // A numeral n has 2n + 3 nodes, whoever computed it.
    for row in &standard_table().rows {
        let number = row.number;
        let result = match (row.numerals, row.operation) {
            (Numerals::Binary, _) => continue,
            (Numerals::Church, Operation::Successor) => number + 1,
            (Numerals::Church, Operation::Predecessor) => number - 1,
            (Numerals::Church, Operation::Add) => 2 * number,
            (Numerals::Church, Operation::Multiply) => number * number,
            (Numerals::Church, Operation::Factorial) => (1..=number).product(),
            (Numerals::Church, Operation::DotProduct) => 4 * number * number,
            // A comparison and a truth value: three or two binders and a
            // variable.
            (Numerals::Church, Operation::Compare) => {
                assert_eq!(row.measurement.result.tree_nodes, 4);
                continue;
            }
            (Numerals::Church, Operation::Equal) => {
                assert_eq!(row.measurement.result.tree_nodes, 3);
                continue;
            }
        };
        assert_eq!(
            row.measurement.result.tree_nodes,
            2 * result + 3,
            "{} on church {number}",
            row.operation
        );
    }
}

#[test]
fn the_result_of_a_binary_operation_has_five_nodes_per_bit_and_four_more() {
    for row in &standard_table().rows {
        let number = u128::from(row.number);
        let result: u128 = match (row.numerals, row.operation) {
            (Numerals::Church, _) | (_, Operation::Compare | Operation::Equal) => continue,
            (Numerals::Binary, Operation::Successor) => number + 1,
            (Numerals::Binary, Operation::Predecessor) => number - 1,
            (Numerals::Binary, Operation::Add) => 2 * number,
            (Numerals::Binary, Operation::Multiply) => number * number,
            (Numerals::Binary, Operation::Factorial) => (1..=number).product(),
            (Numerals::Binary, Operation::DotProduct) => 4 * number * number,
        };
        let bits = u64::from(u128::BITS - result.leading_zeros());
        assert_eq!(
            row.measurement.result.tree_nodes,
            5 * bits + 4,
            "{} on binary {number}",
            row.operation
        );
    }
}
