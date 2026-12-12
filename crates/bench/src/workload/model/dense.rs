//! A model of one block in which every shape is the width, with dense
//! random weights.
//!
//! As many tokens as positions, and the positions, the keys and the hidden
//! layer all as wide: every matrix of the model is square. Unlike those of
//! the demonstrations, the weights are almost never zero, so every product
//! of the pass is computed, and a pass costs about the cube of the width in
//! products of two numbers.

use lambda_library::components::model::transformer::{DENSE_BITS, dense_tokens, dense_weights};
use lambda_library::cost::law::{Pattern, Seed};
use lambda_library::{Natural, StandardLibrary};

use super::{problem, spelled};
use crate::workload::{Engine, Family, Problem, Size, Workload, WorkloadError};

/// The binary digits of a weight after the point, which is the scale of
/// the model: every weight lies strictly between −1 and 1.
pub const SCALE: usize = DENSE_BITS as usize;

/// The narrowest model.
pub const MINIMUM_WIDTH: Size = Size::new(1);

/// The widest model. Every width is a type of its own, compiled into the
/// harness.
pub const MAXIMUM_WIDTH: Size = Size::new(12);

/// Where the weights are drawn from.
const SEED: Seed = Seed(1);

/// A forward pass of the model of width `N` on the tokens 0 to `N − 1`,
/// with the hard rule.
fn pass<const N: usize>() -> Problem {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let tokens: [Natural; N] = dense_tokens::<N>();
    let store = library.store_mut();
    let pass = components
        .model
        .transformer
        .forward_hard::<SCALE, N, N, N, N, N>()
        .apply_to(SCALE as u64, store)
        .apply_to(dense_weights::<N>(DENSE_BITS, Pattern::Random(SEED)), store)
        .apply_to(tokens.clone(), store);
    let name = format!("a pass of the dense model of width {N} on {}", spelled(&tokens));
    let reference = pass.reference().map(<[Natural; N]>::as_slice);
    problem(name, library.store(), pass.term().term(), reference)
}

/// A forward pass of the dense model whose width is `size`.
///
/// # Errors
///
/// Fails if `size` is below [`MINIMUM_WIDTH`] or past [`MAXIMUM_WIDTH`].
///
/// # Panics
///
/// Panics where [`StandardLibrary::new`] does: if a definition file built
/// into the library is broken.
pub fn problems(size: Size) -> Result<Vec<Problem>, WorkloadError> {
    let problem = match size.get() {
        0 => return Err(WorkloadError::SizeTooSmall { size, minimum: MINIMUM_WIDTH }),
        1 => pass::<1>(),
        2 => pass::<2>(),
        3 => pass::<3>(),
        4 => pass::<4>(),
        5 => pass::<5>(),
        6 => pass::<6>(),
        7 => pass::<7>(),
        8 => pass::<8>(),
        9 => pass::<9>(),
        10 => pass::<10>(),
        11 => pass::<11>(),
        12 => pass::<12>(),
        _ => return Err(WorkloadError::SizeTooLarge { size, maximum: MAXIMUM_WIDTH }),
    };
    Ok(vec![problem])
}

/// The pass on the machine.
#[must_use]
pub fn workload() -> Workload {
    Workload {
        name: "model/dense".to_owned(),
        family: Family::Model,
        engine: Engine::Machine,
        summary: format!(
            "a forward pass of a model of width n with random weights of {SCALE} bits \
             and a sign, every matrix n × n"
        ),
        size_unit: "the width",
        size: Size::new(10),
        quick_size: Size::new(2),
        build: Box::new(problems),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_width_outside_the_types_is_refused() {
        let size = Size::new(0);
        assert_eq!(
            problems(size).unwrap_err(),
            WorkloadError::SizeTooSmall { size, minimum: MINIMUM_WIDTH }
        );
        let size = Size::new(MAXIMUM_WIDTH.get() + 1);
        assert_eq!(
            problems(size).unwrap_err(),
            WorkloadError::SizeTooLarge { size, maximum: MAXIMUM_WIDTH }
        );
        assert!(problems(MINIMUM_WIDTH).is_ok());
    }
}
