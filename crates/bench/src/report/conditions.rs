//! The conditions of a report, as lines of text.

use super::number::grouped;
use crate::measure::{Conditions, MachineMemory, Profile, SizeChoice};

/// One line per fact a reader needs to judge the times.
pub(super) fn lines(conditions: &Conditions) -> Vec<String> {
    let Conditions { profile, options, processor, logical_processors, load_before, load_after } =
        conditions;
    let mut lines = Vec::new();
    lines.push(match profile {
        Profile::Release => "Build: release.".to_owned(),
        Profile::Debug => {
            "Build: DEBUG. The workloads were checked, but these times say nothing about speed."
                .to_owned()
        }
    });
    lines.push(match options.size {
        SizeChoice::Full => "Sizes: each workload's own.".to_owned(),
        SizeChoice::Quick => "Sizes: each workload's quick size.".to_owned(),
        SizeChoice::Fixed(size) => format!("Sizes: {size} for every workload."),
    });
    lines.push(format!(
        "Repetitions: {} after {} to warm up, each at least {} ms long, on one thread.",
        options.repetitions,
        options.warm_up,
        options.minimum_time.as_secs_f64() * 1e3,
    ));
    let sharing = if options.machine.share_closed_subterms { "shared" } else { "not shared" };
    lines.push(format!(
        "Machine: closed subterms {sharing}; first collection at {} objects, then at {} times \
         the survivors.",
        grouped(options.machine.collection.minimum_objects as u64),
        options.machine.collection.growth_factor,
    ));
    lines.push(
        match options.machine_memory {
            MachineMemory::Fresh => "Machine memory: fresh, a new machine for every run.",
            MachineMemory::Kept => {
                "Machine memory: kept, one machine for every run of a workload, warm-up included."
            }
        }
        .to_owned(),
    );
    if let Some(processor) = processor {
        let count = logical_processors.map_or_else(String::new, |count| {
            let noun = if count == 1 { "processor" } else { "processors" };
            format!(" ({count} logical {noun})")
        });
        lines.push(format!("Processor: {processor}{count}."));
    }
    match (load_before, load_after) {
        (Some(before), Some(after)) => lines.push(format!(
            "Load average over 1, 5 and 15 minutes: {before} before, {after} after."
        )),
        (Some(before), None) => {
            lines.push(format!("Load average over 1, 5 and 15 minutes: {before} before."));
        }
        (None, _) => {}
    }
    lines
}
