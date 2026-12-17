//! `--journal touched`: which applications of a run touched its session.

use std::time::Instant;

use crate::failure::Failure;
use lambda_emulate::run::journal::{ReducedTwice, Sources, Unpacker};
use lambda_term::NodeLimit;

/// The most nodes a constant of the run takes as a term.
const CONSTANT_LIMIT: NodeLimit = NodeLimit::nodes(1 << 32);

/// How many beta-steps of the run the table samples.
const SAMPLES: u64 = 10;

/// Reduces every application the run reduced twice in a row, in a session
/// made from the run's term, and states how many touched the session,
/// what they took and forced, which they were, and at evenly spaced
/// beta-steps of the run what a frame there would reduce: the touched
/// applications before it, and those a later one reads the root of, and
/// the one under way.
pub(crate) fn touched(unpacker: &mut Unpacker, sources: Sources<'_, '_>) -> Result<(), Failure> {
    let started = Instant::now();
    let reduced =
        unpacker.reduce_twice(sources, CONSTANT_LIMIT).map_err(|error| error.to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    let journal = sources.journal;
    let in_run = |twice: &ReducedTwice| {
        journal.entry(twice.entry).cost_in_run.map_or(0, |cost| cost.beta_steps)
    };
    let differ = reduced.iter().filter(|twice| twice.first.beta_steps != in_run(twice)).count();
    let total: u64 = reduced.iter().map(|twice| twice.first.beta_steps).sum();
    let touched: Vec<&ReducedTwice> = reduced.iter().filter(|twice| twice.touched()).collect();
    let touched_steps: u64 = touched.iter().map(|twice| twice.first.beta_steps).sum();
    let read: Vec<&ReducedTwice> =
        reduced.iter().filter(|twice| !twice.touched() && twice.read_later).collect();
    let read_steps: u64 = read.iter().map(|twice| twice.first.beta_steps).sum();
    let instructions =
        reduced.iter().filter(|twice| twice.first.instructions != twice.again.instructions).count();
    let forced: u64 =
        touched.iter().map(|twice| twice.first.beta_steps.abs_diff(twice.again.beta_steps)).sum();
    println!(
        "Reduced twice in a row, in {seconds:.1} s: {} applications, {differ} of which took \
         other beta-steps than in the run; {} touched the session, {:.2}% of them, taking \
         {touched_steps} of the {total} beta-steps ({:.2}%), {forced} of which forced what the \
         applications after them found forced; {} more, taking {read_steps} beta-steps, are \
         read as roots by later applications; {instructions} took other instructions the \
         second time.",
        reduced.len(),
        touched.len(),
        100.0 * touched.len() as f64 / reduced.len().max(1) as f64,
        100.0 * touched_steps as f64 / total.max(1) as f64,
        read.len(),
    );
    println!("entry\tcomponent\tfirst\tagain\tread later");
    for twice in reduced.iter().filter(|twice| twice.touched() || twice.read_later) {
        let entry = journal.entry(twice.entry);
        println!(
            "{}\t{}\t{}\t{}\t{}",
            twice.entry.index(),
            journal.component(entry.component).name,
            twice.first.beta_steps,
            twice.again.beta_steps,
            twice.read_later
        );
    }
    println!(
        "beta-step\ttouched before\ttheir beta-steps\tquiet before\tunder way\tits beta-steps"
    );
    for sample in 1..=SAMPLES {
        let at = total / (SAMPLES + 1) * sample;
        let (mut before, mut count, mut steps, mut quiet) = (0_u64, 0, 0_u64, 0);
        let mut under_way = None;
        for twice in &reduced {
            let cost = twice.first.beta_steps;
            if before + cost > at {
                under_way = Some(twice);
                break;
            }
            before += cost;
            if twice.touched() || twice.read_later {
                count += 1;
                steps += cost;
            } else {
                quiet += 1;
            }
        }
        let (name, cost) = under_way.map_or(("none", 0), |twice| {
            let entry = journal.entry(twice.entry);
            (journal.component(entry.component).name, twice.first.beta_steps)
        });
        println!("{at}\t{count}\t{steps}\t{quiet}\t{name}\t{cost}");
    }
    Ok(())
}
