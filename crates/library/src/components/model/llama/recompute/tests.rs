use super::*;

#[test]
fn the_costs_of_the_cache_and_of_recomputing_are_those_in_the_documentation() {
    assert_eq!(
        RecomputeCosts::standard().unwrap().to_string(),
        include_str!("../recompute.md"),
        "regenerate with `cargo run -p lambda-library --example cost_table llama-cache > \
         crates/library/src/components/model/llama/recompute.md` and say why the numbers \
         moved"
    );
}

#[test]
fn a_position_between_two_measured_is_estimated_in_proportion() {
    let cost = |beta_steps, peak_survivors| Cost { beta_steps, instructions: 0, peak_survivors };
    let part = PositionalCost {
        part: "part".into(),
        applications: 1,
        costs: vec![cost(10, 1), cost(160, 2), cost(640, 3), cost(2560, 4)],
    };
    assert_eq!(part.at(1), cost(10, 1));
    assert_eq!(part.at(16), cost(160, 2));
    assert_eq!(part.at(6), cost(60, 1));
    assert_eq!(part.at(40), cost(400, 2));
}

#[test]
#[should_panic(expected = "position 257 is past the positions measured")]
fn a_position_past_those_measured_is_refused() {
    let part = PositionalCost {
        part: "part".into(),
        applications: 1,
        costs: vec![Cost::default(); POSITIONS.len()],
    };
    let _ = part.at(257);
}
