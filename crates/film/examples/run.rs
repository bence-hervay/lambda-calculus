//! A run a storyboard names, made and measured: what it wrote, the
//! applications it made by component, and what reading back its term
//! costs at the beta-steps given.
//!
//! ```sh
//! cargo run --release -p lambda-film --example run -- STORYBOARD RUN [STEPS,STEPS,…]
//! ```

use std::collections::BTreeMap;
use std::rc::Rc;
use std::time::Instant;

use lambda_film::source::{RecordedRun, RunTerm, RunTermOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [path, name, rest @ ..] = arguments.as_slice() else {
        return Err("usage: run STORYBOARD RUN [STEPS,STEPS,…]".into());
    };
    let text = std::fs::read_to_string(path)?;
    let storyboard = lambda_film::read(&text).map_err(|error| error.to_string())?;
    let spec = storyboard
        .runs
        .iter()
        .find(|run| &run.name == name)
        .ok_or_else(|| format!("{path} has no run called {name}"))?;
    let started = Instant::now();
    let run = Rc::new(RecordedRun::new(spec)?);
    println!(
        "{} tokens in {:.1} s: {:?}",
        run.tokens().len(),
        started.elapsed().as_secs_f64(),
        String::from_utf8_lossy(run.text())
    );
    println!("{} beta-steps in {} applications", run.total(), run.intervals().len());
    let mut components: BTreeMap<&str, (u64, u64, u64)> = BTreeMap::new();
    for interval in run.intervals() {
        let entry = components.entry(interval.component).or_insert((0, 0, interval.start));
        entry.0 += 1;
        entry.1 += interval.end - interval.start;
    }
    println!("component\tapplications\tbeta-steps\tfirst starts at");
    for (component, (count, steps, first)) in &components {
        println!("{component}\t{count}\t{steps}\t{first}");
    }
    let steps: Vec<u64> = match rest.first() {
        Some(list) => list.split(',').map(str::parse).collect::<Result<_, _>>()?,
        None => Vec::new(),
    };
    let mut term = RunTerm::new(Rc::clone(&run), RunTermOptions::DEFAULT)?;
    for beta_steps in steps {
        let started = Instant::now();
        term.reach(beta_steps)?;
        println!(
            "at {beta_steps}: {:.2} s, the term {} nodes, the store {} nodes",
            started.elapsed().as_secs_f64(),
            term.nodes(),
            term.store().len()
        );
    }
    Ok(())
}
