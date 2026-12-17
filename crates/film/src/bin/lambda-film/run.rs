//! `run`: a run a storyboard names, made and measured.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Instant;

use clap::Args;
use lambda_diagram::{Layouter, Style};
use lambda_film::read;
use lambda_film::source::{RecordOptions, RecordedRun, RunTerm, RunTermOptions};
use lambda_syntax::blc::encoded_length;

use crate::failure::Failure;
use crate::models::Models;

/// Make a run a storyboard names, and measure it
///
/// Prints what the run wrote, its beta-steps, the applications it made by
/// component, the beta-step by which each piece of its text is on its
/// page, which is what a storyboard's beats are set by, and, at each of
/// the beta-steps given, where the regions of its term are drawn, what
/// reading the term back costs, and its length in bits of binary lambda
/// calculus, as the film's counter shows it. Every number is written
/// without commas, one line a fact.
#[derive(Args, Debug)]
#[command(
    after_help = "Needs: the files the run names, under the directory of models: stories.film's \
                  run reads stories260K/stories260K.bin and stories260K/tok512.bin \
                  (docs/models.md).\n\
                  Example: lambda-film run crates/film/storyboards/stories.film stories"
)]
pub struct Run {
    /// The storyboard
    storyboard: PathBuf,
    /// The name of the run
    name: String,
    /// The beta-steps at which to read back the run's term
    #[arg(value_name = "STEPS,STEPS,…", value_delimiter = ',', default_value = "0")]
    steps: Vec<u64>,
    #[command(flatten)]
    models: Models,
}

impl Run {
    /// Makes the run and prints what it did.
    pub fn run(&self) -> Result<(), Failure> {
        let path = self.storyboard.display().to_string();
        let text = std::fs::read_to_string(&self.storyboard)
            .map_err(|error| Failure::file(format!("{path}: {error}")))?;
        let storyboard = read(&text).map_err(|error| Failure::storyboard(&path, &text, &error))?;
        let spec =
            storyboard.runs.iter().find(|run| run.name == self.name).ok_or_else(|| {
                Failure::refused(format!("{path} has no run called {}", self.name))
            })?;
        let started = Instant::now();
        let models = self.models.directory();
        let options = RecordOptions { models: Some(&models), ..RecordOptions::default() };
        let run = Rc::new(RecordedRun::new_with(spec, options)?);
        println!(
            "{} tokens in {:.1} s: {:?}",
            run.tokens().len(),
            started.elapsed().as_secs_f64(),
            String::from_utf8_lossy(run.text())
        );
        println!("{} beta-steps in {} applications", run.total(), run.intervals().len());
        applications(&run);
        let mut term = RunTerm::new(Rc::clone(&run), RunTermOptions::DEFAULT)?;
        let mut layouter = Layouter::new(Style::Standard);
        for &beta_steps in &self.steps {
            term.reach(beta_steps)?;
            where_the_regions_are(&mut term, &mut layouter, beta_steps)?;
        }
        for &beta_steps in &self.steps {
            let started = Instant::now();
            term.reach(beta_steps)?;
            println!(
                "at {beta_steps}: {:.2} s, the term {} nodes, the store {} nodes",
                started.elapsed().as_secs_f64(),
                term.nodes(),
                term.store().len()
            );
            let bits = encoded_length(term.store(), term.current());
            println!("at {beta_steps}: {bits} bits in BLC");
        }
        Ok(())
    }
}

/// Prints the applications `run` made, by component, and the beta-step at
/// which each append of its page ends: the prompt is written onto the page
/// by the first append, and each token by one more.
fn applications(run: &RecordedRun) {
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
    println!("append\tends at");
    for nth in 1.. {
        let Some((_, end)) = run.application("display_interleaved_append", nth) else { break };
        println!("{nth}\t{end}");
    }
}

/// Where the run's term at `beta_steps` draws each of its regions: how
/// many parts of it are found, the columns they span and how many they
/// take, of the picture's.
fn where_the_regions_are(
    term: &mut RunTerm,
    layouter: &mut Layouter,
    beta_steps: u64,
) -> Result<(), Failure> {
    let regions = term.regions()?;
    let whole = term.current();
    let size = layouter.picture_size(term.store(), whole);
    println!("at {beta_steps}: the picture {} by {}", size.width, size.height);
    let parts: Vec<_> = regions.iter().map(|&(_, part)| part).collect();
    let found = layouter.locate(term.store(), whole, &parts);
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
    let mut spans: BTreeMap<String, Span> = BTreeMap::new();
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
