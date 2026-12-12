//! The period model generating one token after another.
//!
//! A step runs the model on the window of its last four tokens and appends
//! the token it chooses; the window shifts once it is full. Only the output
//! at the last position is read, so a step computes the keys and the values
//! of every position but the queries, the feed-forward layer and the
//! unembedding of the last only, and costs about half of a whole pass.

use lambda_library::components::model::transformer::{DEMONSTRATION_SCALE, period};
use lambda_library::{Natural, StandardLibrary};

use super::{problem, spelled};
use crate::workload::{Engine, Family, Problem, Size, Workload, WorkloadError};

/// The most steps a run takes: some ten seconds of work.
pub const MAXIMUM_STEPS: Size = Size::new(50_000);

/// The prompt every run starts from, which the model continues for ever.
const PROMPT: [u64; 3] = [2, 1, 3];

/// The token the window is padded with while it is shorter than the model.
const PAD: u64 = 0;

/// `size` steps of generation by the period model from [`PROMPT`], with
/// the hard rule and the causal mask.
///
/// # Errors
///
/// Fails if `size` is past [`MAXIMUM_STEPS`].
///
/// # Panics
///
/// Panics where [`StandardLibrary::new`] does: if a definition file built
/// into the library is broken.
pub fn problems(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    if size > MAXIMUM_STEPS {
        return Err(WorkloadError::SizeTooLarge { size, maximum: MAXIMUM_STEPS });
    }
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let prompt: Vec<Natural> = PROMPT.map(Natural::from).to_vec();
    let store = library.store_mut();
    let generated = components
        .model
        .generation
        .generate_hard::<DEMONSTRATION_SCALE, 4, 4, 12, 4, 4>()
        .apply_to(DEMONSTRATION_SCALE as u64, store)
        .apply_to(period(), store)
        .apply_to(Natural::from(PAD), store)
        .apply_to(size.get(), store)
        .apply_to(prompt.clone(), store);
    let name = format!("{size} steps of the period model after {}", spelled(&prompt));
    let reference = generated.reference().map(Vec::as_slice);
    Ok(vec![problem(name, library.store(), generated.term().term(), reference)])
}

/// The generation on the machine.
#[must_use]
pub fn workload() -> Workload {
    Workload {
        name: "model/generate".to_owned(),
        family: Family::Model,
        engine: Engine::Machine,
        summary: "n tokens generated one after another by the period model, from 2 1 3".to_owned(),
        size_unit: "steps",
        size: Size::new(150),
        quick_size: Size::new(2),
        build: Box::new(problems),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::workload::Expectation;

    #[test]
    fn the_window_continues_the_period_of_the_prompt() {
        let [problem] = <[Problem; 1]>::try_from(problems(Size::new(5)).unwrap())
            .unwrap_or_else(|_| panic!("one problem"));
        let Expectation::BinaryNumerals(window) = problem.expectation else {
            panic!("a window of tokens");
        };
        // 2 1 3, then 2 1 3 2 1: the window keeps the last four.
        assert_eq!(window, [1, 3, 2, 1]);
    }

    #[test]
    fn a_run_past_the_maximum_is_refused() {
        let size = Size::new(MAXIMUM_STEPS.get() + 1);
        assert_eq!(
            problems(size).unwrap_err(),
            WorkloadError::SizeTooLarge { size, maximum: MAXIMUM_STEPS }
        );
    }
}
