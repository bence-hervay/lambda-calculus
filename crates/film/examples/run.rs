//! A run a storyboard names, made and measured: what it wrote, the
//! applications it made by component, the beta-step by which each piece
//! of its text is on its page, and what reading back its term costs at
//! the beta-steps given, and where its regions are drawn then.
//!
//! ```sh
//! cargo run --release -p lambda-film --example run -- STORYBOARD RUN [STEPS,STEPS,…]
//! ```
//!
//! The files a run names by relative paths are under `$LAMBDA_MODELS`, or
//! the current directory if it is not set.

use std::collections::BTreeMap;
use std::rc::Rc;
use std::time::Instant;

use lambda_diagram::{Layouter, Style};
use lambda_film::source::{RecordOptions, RecordedRun, RunTerm, RunTermOptions};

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
    let models = std::env::var_os("LAMBDA_MODELS").map(std::path::PathBuf::from);
    let options = RecordOptions { models: models.as_deref(), ..RecordOptions::default() };
    let run = Rc::new(RecordedRun::new_with(spec, options)?);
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
    // The prompt is written onto the page by the first append, and each
    // token by one more: the times a storyboard's beats are set by.
    println!("append\tends at");
    for nth in 1.. {
        let Some((_, end)) = run.application("display_interleaved_append", nth) else { break };
        println!("{nth}\t{end}");
    }
    let steps: Vec<u64> = match rest.first() {
        Some(list) => list.split(',').map(str::parse).collect::<Result<_, _>>()?,
        None => Vec::new(),
    };
    let mut term = RunTerm::new(Rc::clone(&run), RunTermOptions::DEFAULT)?;
    let mut layouter = Layouter::new(Style::Standard);
    for &beta_steps in &steps {
        term.reach(beta_steps)?;
        where_the_regions_are(&mut term, &mut layouter, beta_steps)?;
    }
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

/// Where the run's term at `beta_steps` draws each of its regions: how
/// many parts of it are found, the columns they span and how many they
/// take, of the picture's.
fn where_the_regions_are(
    term: &mut RunTerm,
    layouter: &mut Layouter,
    beta_steps: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let regions = term.regions()?;
    let whole = term.current();
    let size = layouter.picture_size(term.store(), whole);
    println!("at {beta_steps}: the picture {} by {}", size.width, size.height);
    let parts: Vec<_> = regions.iter().map(|&(_, part)| part).collect();
    let found = layouter.locate(term.store(), whole, &parts);
    let mut spans: BTreeMap<String, Span> = BTreeMap::new();
    // The parts wider than a hundredth of the picture, where they are.
    for (&(region, _), placement) in regions.iter().zip(&found) {
        if let Some(placed) = placement
            && placed.size.width * 100 > size.width
        {
            println!(
                "  {region}: columns {}..{}, rows {}..{}",
                placed.left,
                placed.left + placed.size.width,
                placed.top,
                placed.top + placed.size.height
            );
        }
    }
    for (&(region, _), placement) in regions.iter().zip(found) {
        let span = spans.entry(region.name().to_owned()).or_default();
        span.parts += 1;
        if let Some(placed) = placement {
            span.found += 1;
            span.left = span.left.min(placed.left);
            span.right = span.right.max(placed.left + placed.size.width);
            span.columns += placed.size.width;
            span.top = span.top.min(placed.top);
            span.bottom = span.bottom.max(placed.top + placed.size.height);
        }
    }
    println!("region\tfound\tof\tcolumns\trows\twidth");
    for (name, span) in spans {
        println!(
            "{name}\t{}\t{}\t{}..{}\t{}..{}\t{}",
            span.found, span.parts, span.left, span.right, span.top, span.bottom, span.columns
        );
    }
    Ok(())
}

/// The parts of a region and where they are drawn.
struct Span {
    parts: u32,
    found: u32,
    left: u64,
    right: u64,
    top: u64,
    bottom: u64,
    columns: u64,
}

impl Default for Span {
    fn default() -> Self {
        Self { parts: 0, found: 0, left: u64::MAX, right: 0, top: u64::MAX, bottom: 0, columns: 0 }
    }
}
