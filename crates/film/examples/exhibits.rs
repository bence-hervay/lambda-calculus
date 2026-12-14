//! The exhibits of a showcase and what showing each would take: its
//! picture, its beta-steps as the stepper takes them one at a time and as
//! the machine takes them, and its shared forms along the way.
//!
//! ```sh
//! cargo run --release -p lambda-film --example exhibits
//! ```

use std::time::Instant;

use lambda_diagram::{Layouter, Style};
use lambda_film::source::exhibit::EXHIBITS;
use lambda_library::StandardLibrary;
use lambda_reduce::{Fuel, Machine, MachineOptions, Outcome, ReadBackLimit, Stepper, Strategy};
use lambda_term::NodeLimit;

const STEPPER_STEPS: u64 = 20_000;
const MACHINE_STEPS: u64 = 1_000_000_000;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    println!(
        "exhibit\twritten\twidth\theight\tsegments\tstepper\tmachine\tseconds\tshared forms at 1/4 1/2 3/4"
    );
    for exhibit in EXHIBITS {
        let term = exhibit.build(&components, &mut library);
        let written = exhibit.written(&components, library.store_mut());
        let mut store = library.store().clone();
        let mut layouter = Layouter::new(Style::Standard);
        let unlinked = layouter.extent(&store, written);
        let extent = layouter.extent(&store, term);

        let mut stepper = Stepper::new(Strategy::NormalOrder);
        let mut at = term;
        let mut steps = 0;
        while steps < STEPPER_STEPS {
            match stepper.step(&mut store, at)? {
                Some(step) => {
                    at = step.term;
                    steps += 1;
                }
                None => break,
            }
        }
        let stepped =
            if steps < STEPPER_STEPS { steps.to_string() } else { format!(">{STEPPER_STEPS}") };

        let started = Instant::now();
        let mut machine = Machine::new(&store, term, MachineOptions::DEFAULT)?;
        let outcome =
            machine.run(&mut store, Fuel::steps(MACHINE_STEPS), ReadBackLimit::UNLIMITED)?;
        let total = machine.metrics().beta_steps;
        let seconds = started.elapsed().as_secs_f64();
        let finished = matches!(outcome, Outcome::Finished(_));
        let mut forms = Vec::new();
        if finished {
            for quarter in 1..=3 {
                let mut machine = Machine::new(&store, term, MachineOptions::DEFAULT)?;
                machine.run(
                    &mut store,
                    Fuel::steps(total * quarter / 4),
                    ReadBackLimit::UNLIMITED,
                )?;
                let form = machine.shared_form(&mut store, NodeLimit::nodes(50_000_000))?;
                let extent = layouter.extent(&store, form.term());
                forms.push(format!("{}n {}x{}", form.nodes(), extent.width, extent.height));
            }
        }
        println!(
            "{}\t{}x{}\t{}\t{}\t{}\t{}\t{}{}\t{:.2}\t{}",
            exhibit.name,
            unlinked.width,
            unlinked.height,
            extent.width,
            extent.height,
            extent.segments,
            stepped,
            total,
            if finished { "" } else { "+" },
            seconds,
            forms.join(" | ")
        );
    }
    Ok(())
}
