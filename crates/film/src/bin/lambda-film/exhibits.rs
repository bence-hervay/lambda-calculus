//! `exhibits`: the library's components a film can show, and what each
//! costs to draw and to reduce.

use std::fmt::Display;
use std::time::Instant;

use clap::Args;
use lambda_diagram::{Layouter, Style};
use lambda_film::source::exhibit::{EXHIBITS, Exhibit};
use lambda_library::{Components, Library, StandardLibrary};
use lambda_reduce::{Fuel, Machine, MachineOptions, Outcome, ReadBackLimit, Stepper, Strategy};
use lambda_term::NodeLimit;

use crate::failure::Failure;

/// The most beta-steps the stepper takes on an exhibit.
const STEPPER_STEPS: u64 = 20_000;

/// The most beta-steps the machine takes on an exhibit.
const MACHINE_STEPS: u64 = 1_000_000_000;

/// The most nodes of a shared form read back a quarter of the way.
const SHARED_FORM_NODES: u64 = 50_000_000;

/// List the exhibits a storyboard can show, and what each costs
///
/// One line an exhibit, by tabs: its diagram as written and as linked
/// (width, height and segments), the beta-steps the stepper takes on it
/// (at most 20,000) and the machine (at most a billion, a `+` if that is
/// not its normal form), the seconds the machine took, and the size of its
/// shared form a quarter, a half and three quarters of the way.
#[derive(Args, Debug)]
#[command(after_help = "Example: lambda-film exhibits")]
pub struct Exhibits {}

impl Exhibits {
    /// Measures every exhibit and prints a line for each.
    pub fn run(&self) -> Result<(), Failure> {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        println!(
            "exhibit\twritten\twidth\theight\tsegments\tstepper\tmachine\tseconds\tshared forms \
             at 1/4 1/2 3/4"
        );
        for exhibit in EXHIBITS {
            println!("{}", measured(exhibit, &components, &mut library)?);
        }
        Ok(())
    }
}

/// The line of `exhibit`.
fn measured(
    exhibit: &Exhibit,
    components: &Components,
    library: &mut Library,
) -> Result<String, Failure> {
    let term = exhibit.build(components, library);
    let written = exhibit.written(components, library.store_mut());
    let mut store = library.store().clone();
    let mut layouter = Layouter::new(Style::Standard);
    let unlinked = layouter.extent(&store, written);
    let extent = layouter.extent(&store, term);

    let mut stepper = Stepper::new(Strategy::NormalOrder);
    let mut at = term;
    let mut steps = 0;
    while steps < STEPPER_STEPS {
        match stepper.step(&mut store, at).map_err(refused)? {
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
    let mut machine = Machine::new(&store, term, MachineOptions::DEFAULT).map_err(refused)?;
    let outcome = machine
        .run(&mut store, Fuel::steps(MACHINE_STEPS), ReadBackLimit::UNLIMITED)
        .map_err(refused)?;
    let total = machine.metrics().beta_steps;
    let seconds = started.elapsed().as_secs_f64();
    let finished = matches!(outcome, Outcome::Finished(_));
    let mut forms = Vec::new();
    if finished {
        for quarter in 1..=3 {
            let mut machine =
                Machine::new(&store, term, MachineOptions::DEFAULT).map_err(refused)?;
            machine
                .run(&mut store, Fuel::steps(total * quarter / 4), ReadBackLimit::UNLIMITED)
                .map_err(refused)?;
            let form = machine
                .shared_form(&mut store, NodeLimit::nodes(SHARED_FORM_NODES))
                .map_err(refused)?;
            let extent = layouter.extent(&store, form.term());
            forms.push(format!("{}n {}x{}", form.nodes(), extent.width, extent.height));
        }
    }
    Ok(format!(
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
    ))
}

/// A reduction that could not go on, refused.
fn refused(error: impl Display) -> Failure {
    Failure::refused(error.to_string())
}
