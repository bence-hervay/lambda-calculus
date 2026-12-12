use super::*;

#[test]
fn an_instruction_the_fuel_did_not_reach_is_not_counted() {
    // I I: five instructions, the second of which is the beta-step.
    let mut store = TermStore::new();
    let term = parse(&mut store, &format!("{IDENTITY} {IDENTITY}"));
    let whole = normalize(&mut store, term, Fuel::UNLIMITED);

    let mut machine = Machine::new(&store, term, MachineConfig::default());
    assert_eq!(machine.run(&mut store, Fuel::steps(0)), Outcome::OutOfFuel);
    let at_the_pause = machine.metrics().instructions;
    // Standing in front of the step any number of times changes nothing.
    assert_eq!(machine.run(&mut store, Fuel::steps(0)), Outcome::OutOfFuel);
    assert_eq!(machine.metrics().instructions, at_the_pause);
    assert_eq!(machine.run(&mut store, Fuel::steps(1)), Outcome::Finished);
    assert_eq!(machine.metrics().instructions, whole.metrics.instructions);
}

#[test]
fn pausing_changes_no_metric_of_the_work_done() {
    let multiply = "(λm n f. m (n f))";
    let sources = [
        format!("{multiply} {} {}", church(4), church(5)),
        format!("λz. {} (λx. z x) ({IDENTITY} z)", church(3)),
        format!("(λx. x x p) ({IDENTITY} {IDENTITY}) q"),
    ];
    for config in configurations() {
        for source in &sources {
            let mut store = TermStore::new();
            let term = parse(&mut store, source);
            let whole = Normalizer { config }.reduce(&mut store, term, Fuel::UNLIMITED);
            for slice in 1..4 {
                let mut machine = Machine::new(&store, term, config);
                while machine.run(&mut store, Fuel::steps(slice)) == Outcome::OutOfFuel {}
                let paused = machine.metrics();
                assert_eq!(machine.result(), Some(whole.term));
                assert_eq!(paused.beta_steps, whole.metrics.beta_steps);
                assert_eq!(paused.instructions, whole.metrics.instructions, "{source}");
                assert_eq!(paused.thunks_created, whole.metrics.thunks_created);
                assert_eq!(paused.thunks_forced, whole.metrics.thunks_forced);
            }
        }
    }
}

#[test]
fn a_machine_describes_where_it_stands_in_a_few_words() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &format!("{OMEGA} p"));
    let mut machine = Machine::new(&store, term, MachineConfig::DEFAULT);
    assert_eq!(machine.run(&mut store, Fuel::steps(1_000)), Outcome::OutOfFuel);
    let description = format!("{machine:?}");
    assert!(
        description.starts_with(
            "Machine { control: Continue, free_depth: Depth(2), depth: Depth(2), stack: 3, \
             heap: 1003, config: MachineConfig {"
        ),
        "{description}"
    );
    assert!(description.contains("beta_steps: 1000"), "{description}");
    assert!(description.ends_with(".. }"), "{description}");
    assert!(description.len() < 600, "a thousand steps in: {description}");

    let finished = parse(&mut store, "λa. a");
    let mut machine = Machine::new(&store, finished, MachineConfig::DEFAULT);
    assert_eq!(machine.run(&mut store, Fuel::steps(0)), Outcome::Finished);
    assert!(format!("{machine:?}").starts_with("Machine { control: Halted, free_depth: Depth(0)"));
}

#[test]
fn a_normalizer_is_made_of_the_configuration_of_its_machines() {
    let config = MachineConfig { share_closed_subterms: false, ..MachineConfig::DEFAULT };
    assert_eq!(Normalizer::new(config), Normalizer { config });
    assert_eq!(Normalizer::new(MachineConfig::DEFAULT), Normalizer::default());
}
