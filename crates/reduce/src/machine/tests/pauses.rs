use super::*;

#[test]
fn an_instruction_the_fuel_did_not_reach_is_not_counted() {
    // I I: five instructions, the second of which is the beta-step.
    let mut store = TermStore::new();
    let term = parse(&mut store, &format!("{IDENTITY} {IDENTITY}"));
    let whole = normalized(&mut store, term, Fuel::UNLIMITED);

    let mut machine = Machine::new(&store, term, MachineOptions::default()).unwrap();
    assert!(
        !machine.run(&mut store, Fuel::steps(0), ReadBackLimit::DEFAULT).unwrap().is_finished()
    );
    let at_the_pause = machine.metrics().instructions;
    // Standing in front of the step any number of times changes nothing.
    assert!(
        !machine.run(&mut store, Fuel::steps(0), ReadBackLimit::DEFAULT).unwrap().is_finished()
    );
    assert_eq!(machine.metrics().instructions, at_the_pause);
    assert!(machine.run(&mut store, Fuel::steps(1), ReadBackLimit::DEFAULT).unwrap().is_finished());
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
    for options in machine_options() {
        for source in &sources {
            let mut store = TermStore::new();
            let term = parse(&mut store, source);
            let whole = reduced(options, &mut store, term, Fuel::UNLIMITED);
            for slice in 1..4 {
                let mut machine = Machine::new(&store, term, options).unwrap();
                while !machine
                    .run(&mut store, Fuel::steps(slice), ReadBackLimit::DEFAULT)
                    .unwrap()
                    .is_finished()
                {}
                let paused = machine.metrics();
                assert_eq!(machine.result(), Some(whole.term()));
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
    let mut machine = Machine::new(&store, term, MachineOptions::DEFAULT).unwrap();
    assert!(
        !machine.run(&mut store, Fuel::steps(1_000), ReadBackLimit::DEFAULT).unwrap().is_finished()
    );
    let description = format!("{machine:?}");
    assert!(
        description.starts_with(
            "Machine { control: Continue, free_depth: Depth(2), depth: Depth(2), stack: 3, \
             heap: 1003, options: MachineOptions {"
        ),
        "{description}"
    );
    assert!(description.contains("beta_steps: 1000"), "{description}");
    assert!(description.ends_with(".. }"), "{description}");
    assert!(description.len() < 600, "a thousand steps in: {description}");

    let finished = parse(&mut store, "λa. a");
    let mut machine = Machine::new(&store, finished, MachineOptions::DEFAULT).unwrap();
    assert!(machine.run(&mut store, Fuel::steps(0), ReadBackLimit::DEFAULT).unwrap().is_finished());
    assert!(format!("{machine:?}").starts_with("Machine { control: Halted, free_depth: Depth(0)"));
}

#[test]
fn a_normalizer_is_made_of_the_configuration_of_its_machine() {
    let options = MachineOptions { share_closed_subterms: false, ..MachineOptions::DEFAULT };
    assert_eq!(Normalizer::new(options).options(), options);
    assert_eq!(Normalizer::default().options(), MachineOptions::DEFAULT);
}

#[test]
fn a_normalizer_out_of_fuel_hands_back_the_machine_and_builds_nothing_for_it() {
    // A doubling that stops in the middle: the term it has reached is far
    // larger than what the machine holds, and nobody asked for it.
    let source = format!("{} {} p", church(3), church(3));
    let mut store = TermStore::new();
    let term = parse(&mut store, &source);
    let whole = reduced(MachineOptions::DEFAULT, &mut store, term, Fuel::UNLIMITED);
    let fuel = Fuel::steps(whole.metrics.beta_steps / 2);

    let mut bare_store = store.clone();
    let mut bare = Machine::new(&bare_store, term, MachineOptions::DEFAULT).unwrap();
    assert!(!bare.run(&mut bare_store, fuel, ReadBackLimit::DEFAULT).unwrap().is_finished());

    let nodes = store.len();
    let reduction = Normalizer::default().reduce(&mut store, term, fuel).unwrap();
    assert_eq!(store.len() - nodes, bare_store.len() - nodes, "no more than a bare run");
    assert_eq!(&reduction.metrics, bare.metrics());
    let Outcome::OutOfFuel(mut paused) = reduction.outcome else {
        panic!("{source} finished in {fuel:?}");
    };
    // Resumed, it arrives where an uninterrupted run does.
    assert!(paused.run(&mut store, Fuel::UNLIMITED, ReadBackLimit::DEFAULT).unwrap().is_finished());
    assert_eq!(paused.result(), whole.finished());
    assert_eq!(paused.metrics().beta_steps, whole.metrics.beta_steps);
}
