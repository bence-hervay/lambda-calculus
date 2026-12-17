//! The run's journal checked, application by application and as the one
//! term of the whole run, and that term written in binary lambda calculus
//! and reduced again.

use std::io::Write;
use std::time::Instant;

use lambda_emulate::run::journal::{Checked, EntryIndex, HeldTable, Journal, Sources, Unpacker};
use lambda_library::Library;
use lambda_library::cost::DEFAULT_NODE_LIMIT;
use lambda_reduce::{Fuel, MachineOptions, Normalizer, ReadBackLimit};
use lambda_syntax::blc;
use lambda_term::NodeLimit;

use super::request::Staged;
use crate::failure::{Failure, file_failed, refused};

/// Rebuilds and reduces every application of `journal` no descent
/// encloses and every one the run reduced, checks each reduces to the
/// recorded result, states what they cost in the run's session, which
/// took `session` beta-steps, and alone, then writes the run as one term
/// if the request asks.
pub fn check_journal(
    request: &Staged,
    mut journal: Journal,
    session: u64,
    library: &Library,
    held: &HeldTable<'_>,
) -> Result<(), Failure> {
    let size = journal.size();
    println!(
        "\nThe journal: {} entries, {} arguments, {} components, {} names, {} values in {} bytes.",
        size.entries,
        size.arguments,
        size.components,
        size.names,
        size.values,
        size.value_bits.div_ceil(8)
    );
    let started = Instant::now();
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    let (mut reduced, mut in_run, mut alone) = (0, 0_u64, 0_u64);
    let (mut native, mut native_alone) = (0, 0_u64);
    for index in 0..journal.len() {
        let entry = EntryIndex::new(index);
        let recorded = *journal.entry(entry);
        if recorded.parent.is_some() && recorded.cost_in_run.is_none() {
            continue;
        }
        let checked = unpacker
            .check(&mut journal, library, held, entry, Fuel::UNLIMITED)
            .map_err(|error| format!("entry {index}: {error}"))?;
        let Checked::Agrees(cost) = checked else {
            return Err(refused!("entry {index} ran out of unlimited fuel"));
        };
        if let Some(run) = recorded.cost_in_run {
            reduced += 1;
            in_run += run.beta_steps;
            alone += cost.beta_steps;
        } else {
            native += 1;
            native_alone += cost.beta_steps;
        }
    }
    println!(
        "Rebuilt and reduced {} applications in {:.1} s, every one to its recorded result. \
         The {reduced} the run reduced took {in_run} beta-steps in the run's session \
         ({session} in all), and take {alone} rebuilt each alone; the {native} it did not \
         take {native_alone} alone.",
        reduced + native,
        started.elapsed().as_secs_f64()
    );
    let sources = Sources { journal: &journal, library, held };
    let nodes = unpacker.chain_nodes(sources).map_err(|error| error.to_string())?;
    println!("The run as one term takes at least {nodes} nodes besides its constants.");
    let Some(limit) = request.chain_limit else { return Ok(()) };
    let limit = NodeLimit::nodes(limit);
    let started = Instant::now();
    let mut chain = unpacker.chain(sources, limit).map_err(|error| error.to_string())?;
    let built = chain.store.len();
    let mut normalizer = Normalizer::new(MachineOptions::DEFAULT);
    let reduction = normalizer
        .normalize(&mut chain.store, chain.term, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED)
        .map_err(|error| error.to_string())?;
    let result =
        unpacker.chain_result(sources, &mut chain.store).map_err(|error| error.to_string())?;
    if reduction.outcome.finished() != Some(result) {
        return Err(Failure::check("the run's term reduces to something else than its results"));
    }
    let bindings = chain.bindings as u64;
    let taken = reduction.metrics.beta_steps;
    println!(
        "Built it in {built} nodes, {bindings} roots bound, and reduced it to the tuple of the \
         {} results in {taken} beta-steps ({:.1} s): {bindings} to bind its roots and {} \
         against the {in_run} the run took.",
        chain.applications.len(),
        started.elapsed().as_secs_f64(),
        taken.saturating_sub(bindings)
    );
    if taken != bindings + in_run {
        return Err(Failure::check("the run's term costs other than the run and its bindings"));
    }
    let Some(beta_steps) = request.term_at else { return Ok(()) };
    let chain = unpacker.chain_at(sources, limit, beta_steps).map_err(|error| error.to_string())?;
    // The length saturates: a tree can be longer than 2⁶⁴ bits.
    let bits = blc::encoded_length(&chain.store, chain.term);
    let written = if bits == u64::MAX { "2⁶⁴ or more".to_owned() } else { bits.to_string() };
    println!(
        "At beta-step {beta_steps} of the run, {} of its {} applications have their normal \
         forms; its term takes {} nodes, and {written} bits written out.",
        chain.finished,
        chain.applications.len(),
        chain.store.len()
    );
    if let Some(path) = &request.write_term {
        // Written out, the term is its tree, which the graph can be
        // exponentially smaller than.
        let limit = blc::BitLimit::DEFAULT;
        if bits > limit.get() {
            return Err(refused!(
                "the term takes {bits} bits written out, more than the {} allowed",
                limit.get()
            ));
        }
        let file = std::fs::File::create(path).map_err(|error| file_failed!("{path}: {error}"))?;
        blc::write(&chain.store, chain.term, std::io::BufWriter::new(file))
            .map_err(|error| file_failed!("{path}: {error}"))?;
        println!("Wrote it to {path} in binary lambda calculus.");
    }
    Ok(())
}

/// Writes the run's term at its start to `path` in packed binary lambda
/// calculus, reads it back and reduces it on the plain machine, and checks
/// it reaches the run's results in the run's beta-steps and one a binding.
pub fn write_chain(
    request: &Staged,
    path: &str,
    journal: &Journal,
    library: &Library,
    held: &HeldTable<'_>,
) -> Result<(), Failure> {
    let sources = Sources { journal, library, held };
    let limit = request.chain_limit.map_or(DEFAULT_NODE_LIMIT, NodeLimit::nodes);
    let mut unpacker = Unpacker::new(MachineOptions::DEFAULT);
    let chain = unpacker.chain(sources, limit).map_err(|error| error.to_string())?;
    let in_run: u64 = chain
        .applications
        .iter()
        .map(|&entry| journal.entry(entry).cost_in_run.map_or(0, |cost| cost.beta_steps))
        .sum();
    // Written out, the term is its tree, which the graph can be
    // exponentially smaller than.
    let bits = blc::encoded_length(&chain.store, chain.term);
    let allowed = blc::BitLimit::DEFAULT.get() << 4;
    if bits > allowed {
        return Err(refused!("the run's term takes {bits} bits, more than the {allowed} allowed"));
    }
    let file = std::fs::File::create(path).map_err(|error| file_failed!("{path}: {error}"))?;
    let mut writer = std::io::BufWriter::new(file);
    blc::write(&chain.store, chain.term, &mut writer)
        .map_err(|error| format!("{path}: {error}"))?;
    writer.flush().map_err(|error| format!("{path}: {error}"))?;
    println!(
        "The run as one term: {} applications, {} roots bound, {} nodes, {bits} bits; \
         written to {path} in {} bytes.",
        chain.applications.len(),
        chain.bindings,
        chain.store.len(),
        bits.div_ceil(8)
    );
    let bytes = std::fs::read(path).map_err(|error| file_failed!("{path}: {error}"))?;
    let mut store = lambda_term::TermStore::new();
    let (term, _) = blc::decode_prefix(&blc::Bits::from_bytes(&bytes), &mut store)
        .map_err(|error| format!("{path}: {error:?}"))?;
    let started = Instant::now();
    let mut normalizer = Normalizer::new(MachineOptions::DEFAULT);
    let reduction = normalizer
        .normalize(&mut store, term, Fuel::UNLIMITED, ReadBackLimit::UNLIMITED)
        .map_err(|error| error.to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    let result = unpacker.chain_result(sources, &mut store).map_err(|error| error.to_string())?;
    if reduction.outcome.finished() != Some(result) {
        return Err("the term read back reduces to something else than the run's results".into());
    }
    let (taken, bindings) = (reduction.metrics.beta_steps, chain.bindings as u64);
    println!(
        "Read back and reduced on the plain machine to the run's results in {taken} beta-steps \
         ({bindings} to bind its roots and the {in_run} the run took) in {seconds:.1} s, at \
         most {} heap objects.",
        reduction.metrics.peak_heap_objects
    );
    // A session that collects its whole heap may give up a computation a
    // root entered later starts again; the one term keeps it.
    match taken.cmp(&(bindings + in_run)) {
        std::cmp::Ordering::Equal => {}
        std::cmp::Ordering::Less => println!(
            "The session's collections gave up computations it started again, {} beta-steps \
             the one term shares.",
            bindings + in_run - taken
        ),
        std::cmp::Ordering::Greater => {
            return Err(Failure::check(
                "the term read back costs more than the run and its bindings",
            ));
        }
    }
    Ok(())
}
