use lambda_reduce::Fuel;

use crate::StandardLibrary;
use crate::encoding::Encoding;
use crate::library::{Library, NormalizeError, OutOfFuel};
use crate::number::Natural;
use crate::reference::native::binary;
use crate::reference::{ReferenceOverflow, Specified};
use crate::testing::{FUEL, assert_agrees};
use crate::typed::number::Binary;
use crate::typed::{Church, Function, NativeFunction, Typed};

/// The step of the triangular numbers, `n + (n - 1) + … + 1`, as a term and
/// natively: given itself and a number, it adds the number to the result
/// for the number before.
fn triangular_step(
    library: &mut Library,
) -> Specified<Function<Function<Church, Church>, Function<Church, Church>>> {
    let term = library
        .define(
            "triangular_step",
            "λself n. church_is_zero n church_zero (church_add n (self (church_predecessor n)))",
        )
        .unwrap();
    Specified::new(
        Typed::assume(term),
        binary(|itself: NativeFunction<Church, Church>, number: u64| {
            if number == 0 {
                return Ok(0);
            }
            let before = itself(number - 1)?;
            before.checked_add(number).ok_or(ReferenceOverflow { native_type: "u64" })
        }),
    )
}

#[test]
fn the_fixed_point_of_a_step_is_the_recursive_function() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let step = triangular_step(&mut library);
    let triangular = components.recursion.fix.fix().apply(&step, library.store_mut());
    for number in [0, 1, 2, 5, 12] {
        let result = triangular.apply_to(number, library.store_mut());
        assert_eq!(*result.reference().unwrap(), number * (number + 1) / 2);
        assert_agrees(&mut library, &result);
    }
}

#[test]
fn a_fixed_point_has_no_normal_form_of_its_own() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let step = triangular_step(&mut library);
    let triangular = components.recursion.fix.fix().apply(&step, library.store_mut());
    let fuel = Fuel::steps(5_000);
    assert_eq!(
        library.normalize(triangular.term().term(), fuel),
        Err(NormalizeError::OutOfFuel(OutOfFuel { fuel }))
    );
    // The step itself is an ordinary term with a normal form.
    assert!(library.normalize(step.term().term(), fuel).is_ok());
}

#[test]
fn a_step_that_ignores_itself_is_its_own_fixed_point() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let term = library.define("constant_step", "λself. church_successor").unwrap();
    let step: Specified<Function<Function<Church, Church>, Function<Church, Church>>> =
        Specified::new(
            Typed::assume(term),
            binary(|_itself: NativeFunction<Church, Church>, number: u64| number + 1),
        );
    let successor = components.recursion.fix.fix().apply(&step, library.store_mut());
    let result = successor.apply_to(4, library.store_mut());
    assert_eq!(*result.reference().unwrap(), 5);
    assert_agrees(&mut library, &result);
}

#[test]
fn every_level_of_recursion_costs_the_same_number_of_beta_steps() {
    // A recursion that does nothing but recurse: walk to the end of a
    // binary numeral, one level per bit.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let step =
        library.parse("λself n. n binary_zero (λrest. self rest) (λrest. self rest)").unwrap();
    let fix = components.recursion.fix.fix::<Binary, Binary>().term().term();
    let walk = library.store_mut().app(fix, step);
    let mut beta_steps = Vec::new();
    for bits in [8_u32, 16, 32] {
        let number = library.encode::<Binary>(&Natural::from((1_u64 << bits) - 1));
        let applied = library.store_mut().app(walk, number.term());
        let normalized = library.normalize(applied, FUEL).unwrap();
        assert_eq!(Binary::decode(library.store(), normalized.term), Ok(Natural::zero()));
        beta_steps.push(normalized.metrics.beta_steps);
    }
    let per_level = (beta_steps[1] - beta_steps[0]) / 8;
    assert_eq!(beta_steps[1] - beta_steps[0], 8 * per_level);
    assert_eq!(beta_steps[2] - beta_steps[1], 16 * per_level);
    assert!((4..=12).contains(&per_level), "{per_level} beta-steps per level");
}
