//! The demonstrations: a block whose hand-written weights do a task,
//! stacked as many times as the size says.
//!
//! Every copy of the block after the first computes what the second does,
//! so the work grows by the same count with every block: the library states
//! that count as a law. The weights are mostly zero, and a product whose
//! weight is zero is decided without reading the other side, so a pass is
//! mostly walking the entries and adding.

use lambda_library::components::model::transformer::{DEMONSTRATION_SCALE, Demonstration, Weights};
use lambda_library::{Natural, StandardLibrary};

use super::{problem, spelled};
use crate::workload::{Engine, Family, Problem, Size, Workload, WorkloadError};

/// The most blocks a model is stacked to: some ten seconds of work.
pub const MAXIMUM_BLOCKS: Size = Size::new(10_000);

/// The tokens a demonstration is run on. For the indirection every token
/// names another position, so that every value row is computed.
fn tokens(demonstration: Demonstration) -> [Natural; 4] {
    let tokens = match demonstration {
        Demonstration::Reversal => [3, 1, 2, 0],
        Demonstration::Indirection => [2, 0, 3, 1],
        Demonstration::Period => [2, 1, 3, 2],
    };
    tokens.map(Natural::from)
}

/// The forward pass of `demonstration` with its block stacked `size`
/// times, with the hard rule.
///
/// # Errors
///
/// Fails if `size` is past [`MAXIMUM_BLOCKS`].
///
/// # Panics
///
/// Panics where [`StandardLibrary::new`] does: if a definition file built
/// into the library is broken.
pub fn problems(demonstration: Demonstration, size: Size) -> Result<Vec<Problem>, WorkloadError> {
    let blocks = usize::try_from(size.get())
        .ok()
        .filter(|_| size <= MAXIMUM_BLOCKS)
        .ok_or(WorkloadError::SizeTooLarge { size, maximum: MAXIMUM_BLOCKS })?;
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let base = demonstration.weights();
    let weights = Weights { blocks: vec![base.blocks[0].clone(); blocks], ..base };
    let tokens = tokens(demonstration);
    let store = library.store_mut();
    let pass = components
        .model
        .transformer
        .forward_hard::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>()
        .apply_to(DEMONSTRATION_SCALE as u64, store)
        .apply_to(weights, store)
        .apply_to(tokens.clone(), store);
    let name = format!("the {demonstration} with {size} blocks on {}", spelled(&tokens));
    let reference = pass.reference().map(<[Natural; 4]>::as_slice);
    Ok(vec![problem(name, library.store(), pass.term().term(), reference)])
}

/// The forward pass of `demonstration` on the machine.
pub fn workload(demonstration: Demonstration) -> Workload {
    Workload {
        name: format!("model/{demonstration}"),
        family: Family::Model,
        engine: Engine::Machine,
        summary: format!(
            "a forward pass of the {demonstration} model, its block stacked n times, on {}",
            spelled(&tokens(demonstration))
        ),
        size_unit: "blocks",
        size: Size::new(match demonstration {
            Demonstration::Reversal | Demonstration::Period => 40,
            Demonstration::Indirection => 48,
        }),
        quick_size: Size::new(1),
        build: Box::new(move |size| problems(demonstration, size)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tokens_are_what_the_task_reads() {
        for demonstration in [Demonstration::Reversal, Demonstration::Indirection] {
            let tokens = tokens(demonstration);
            assert!(tokens.iter().all(|token| u64::try_from(token).is_ok_and(|token| token < 4)));
        }
        let indirection = tokens(Demonstration::Indirection);
        let mut named = Demonstration::Indirection.task(&indirection).to_vec();
        named.sort();
        assert_eq!(named, [0, 1, 2, 3].map(Natural::from), "every position is selected");
    }

    #[test]
    fn a_stack_past_the_maximum_is_refused() {
        let size = Size::new(MAXIMUM_BLOCKS.get() + 1);
        assert_eq!(
            problems(Demonstration::Reversal, size).unwrap_err(),
            WorkloadError::SizeTooLarge { size, maximum: MAXIMUM_BLOCKS }
        );
    }
}
