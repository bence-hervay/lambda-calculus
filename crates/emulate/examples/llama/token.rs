//! `token`: one step of the model as terms. The integer model is made
//! into the library's Llama and run through a staged run of the library:
//! the positions before the last natively, and the last as the policy
//! says, by default every application reduced as its term and compared
//! with its native definition, and every product of a matrix and a vector
//! descended into, its rows and rescalings reduced. The next token is
//! chosen by the library's choice, reduced too. Every position's logits
//! must be the plain integer pass's, and the token its first greatest.

use std::cell::Cell;
use std::rc::Rc;
use std::time::Instant;

use lambda_emulate::integer::{IntegerForward, IntegerModel};
use lambda_emulate::run::{ComponentPolicy, IntegerChoice, RunOptions, Runner};
use lambda_library::components::model::llama::ModelForward;
use lambda_library::evaluation::{ComponentIdentity, Policy, Stage};
use lambda_library::{Integer, StandardLibrary};

use crate::reading::{parse_ids, read_model};
use crate::widths::Configuration;

pub fn token(directory: &str, options: &[String]) -> Result<(), String> {
    let mut ids = Vec::new();
    let mut configuration: Configuration = "smollm2-135m".parse()?;
    let mut rules = "compare,model_llama_apply=descend".to_owned();
    let mut options = options.iter();
    while let Some(option) = options.next() {
        let value = options.next().ok_or_else(|| format!("`{option}` needs a value"))?;
        match option.as_str() {
            "--ids" => ids = parse_ids(value)?,
            "--configuration" => configuration = value.parse()?,
            "--policy" => rules.clone_from(value),
            _ => return Err(format!("`{option}` is not an option")),
        }
    }
    let Some(&last) = ids.last() else { return Err("no prompt: --ids".to_owned()) };
    let mut rules: ComponentPolicy = rules.parse().map_err(|error| format!("{error}"))?;
    let (model, _) = read_model(directory)?;
    let name = configuration.name();
    let integer = IntegerModel::quantise(&model, configuration.options())
        .map_err(|error| format!("{name}: {error}"))?;
    drop(model);
    let weights = integer.model_weights().map_err(|error| format!("{name}: {error}"))?;
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    let measuring = Rc::new(Cell::new(false));
    let policy = {
        let measuring = Rc::clone(&measuring);
        move |identity: &ComponentIdentity| {
            if measuring.get() { rules.stage(identity) } else { Stage::Native }
        }
    };
    let forward = ModelForward::new(&weights);
    let mut runner = Runner::new(&mut library, forward, None, policy, RunOptions::DEFAULT);
    let mut check = IntegerForward::new(&integer);
    let started = Instant::now();
    for (position, &token) in ids.iter().enumerate() {
        measuring.set(position + 1 == ids.len());
        if measuring.get() {
            println!("{} positions natively in {:.1} s", position, started.elapsed().as_secs_f64());
        }
        let step = Instant::now();
        let logits = runner.step(token).map_err(|error| format!("at {position}: {error}"))?;
        let expected = check.step(token).map_err(|error| format!("at {position}: {error}"))?;
        let expected: Vec<Integer> = expected.iter().map(|&x| Integer::from(x)).collect();
        if logits != expected {
            return Err(format!("at position {position}: the logits differ from the integer pass"));
        }
        if !measuring.get() {
            continue;
        }
        let chosen = runner
            .choose(&logits, &mut IntegerChoice::Greatest)
            .map_err(|error| format!("choice: {error}"))?;
        let greatest = (0..logits.len())
            .fold(0, |best, index| if logits[index] > logits[best] { index } else { best });
        let metrics = *runner.session_metrics();
        let size = runner.session_size();
        println!(
            "position {position}, token {last}: {} beta-steps in {:.1} s, next token {} ({}), \
             the logits the integer pass's",
            metrics.beta_steps,
            step.elapsed().as_secs_f64(),
            chosen.index(),
            if chosen.index() == greatest {
                "its first greatest logit"
            } else {
                "NOT the greatest"
            },
        );
        println!(
            "the session at the end: {} nodes, {} instructions, {} objects on the heap, {} roots",
            size.nodes, size.instructions, size.heap_objects, size.root_entries
        );
    }
    let (journal, ledger) = runner.finish();
    let size = journal.size();
    println!(
        "journal: {} entries, {} arguments, {} components, {} values in {} bytes{}",
        size.entries,
        size.arguments,
        size.components,
        size.values,
        size.value_bits.div_ceil(8),
        journal.failure().map_or_else(String::new, |failure| format!("; {failure}"))
    );
    let (mut applications, mut reduced, mut agreed, mut disagreed) = (0, 0, 0, 0);
    for (component, evidence) in ledger.components() {
        applications += evidence.applications;
        reduced += evidence.reduced;
        agreed += evidence.agreements;
        disagreed += evidence.disagreements;
        if let Some((position, what)) = &evidence.first_disagreement {
            println!("{component} disagreed first at {position:?}: {what}");
        }
    }
    println!(
        "ledger: {applications} applications, {reduced} reduced, {agreed} agreed with the native \
         definition, {disagreed} disagreed"
    );
    Ok(())
}
