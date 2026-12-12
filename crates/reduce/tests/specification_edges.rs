//! The specification's normaliser at an edge its own tests leave open,
//! found by mutation testing: a term within the limit whose very first
//! step grows past it.

use lambda_reduce::Fuel;
use lambda_reduce::specification::{SizeLimit, Unfinished, normalize};
use lambda_term::TermTree;

#[test]
fn a_first_step_past_the_limit_is_reported_as_step_one() {
    let variable = || TermTree::var(0);
    let triple = TermTree::abs(TermTree::app(TermTree::app(variable(), variable()), variable()));
    let first = TermTree::abs(TermTree::abs(TermTree::var(1)));
    let tree = TermTree::app(triple, first);
    let limit = SizeLimit::nodes(10);
    assert_eq!(tree.size(), limit.get(), "the term itself is just within the limit");

    let stopped = normalize(&tree, Fuel::steps(10), limit)
        .expect_err("the first step makes three copies of the argument");
    assert_eq!(
        stopped,
        Unfinished::TooLarge { tree: tree.clone(), beta_steps: 0, nodes: 11, limit }
    );
    assert_eq!(
        stopped.to_string(),
        "the term after step 1 has 11 nodes, more than the limit of 10"
    );
}
