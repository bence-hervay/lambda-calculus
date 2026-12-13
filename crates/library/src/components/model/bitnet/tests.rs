//! The group's terms against their native definitions, reduced and by
//! parts, and the native definitions against the float family's
//! references.

use std::fmt::Debug;

use lambda_reduce::Fuel;

use super::components::RotateHalves;
use crate::StandardLibrary;
use crate::components::ComponentGroup;
use crate::evaluation::{
    Component, ComponentIdentity, Evaluator, Held, HeldName, Output, Passed, Stage, Staged, native,
};
use crate::library::Library;
use crate::number::Floating;
use crate::number::float::network;
use crate::reference::Specified;
use crate::testing::{FUEL, assert_agrees};

type Double = Floating<53, 11>;
type Single = Floating<24, 8>;

/// Enough for the largest application here.
const STAGED_FUEL: Fuel = Fuel::steps(1_000_000_000);

/// `C` on `arguments` natively, reduced and compared, and by its parts,
/// each part reduced and compared: all three the same.
fn agrees<'a, C: Component>(library: &mut Library, arguments: Passed<'a, C>) -> Output<C>
where
    Passed<'a, C>: Copy,
    Output<C>: PartialEq + Debug,
{
    let expected = native::<C>(arguments);
    let mut compared = Staged::new(library, |_: &ComponentIdentity| Stage::Compare, STAGED_FUEL);
    assert_eq!(compared.apply::<C>(arguments).as_ref(), Ok(&expected), "{} reduced", C::NAME);
    let by_parts = |component: &ComponentIdentity| {
        if component.name == C::NAME { Stage::Descend } else { Stage::Compare }
    };
    let mut descended = Staged::new(library, by_parts, STAGED_FUEL);
    assert_eq!(descended.apply::<C>(arguments).as_ref(), Ok(&expected), "{} by parts", C::NAME);
    expected
}

/// The vector of `numbers`, as `P` and `W`'s numbers.
fn numbers<const P: usize, const W: usize>(numbers: &[f64]) -> Vec<Floating<P, W>> {
    numbers
        .iter()
        .map(|&x| crate::number::float::specification::convert::<53, 11, P, W>(Double::from_f64(x)))
        .collect()
}

/// A rotary table of `(c, s)` pairs, held.
fn table<const P: usize, const W: usize>(
    turns: &[(f64, f64)],
) -> Held<Vec<(Floating<P, W>, Floating<P, W>)>> {
    let cosines = numbers::<P, W>(&turns.iter().map(|turn| turn.0).collect::<Vec<_>>());
    let sines = numbers::<P, W>(&turns.iter().map(|turn| turn.1).collect::<Vec<_>>());
    Held::new(HeldName::new("rotary table"), cosines.into_iter().zip(sines).collect())
}

#[test]
fn the_group_checks() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    assert!(components.model.bitnet.check(&mut library, FUEL).is_ok());
}

/// Two heads of four turned by a table of two, and a last entry that
/// stays: entry `i` of each head with entry `i + 2`, by the float
/// family's turn.
fn turns_by_halves<const P: usize, const W: usize>(library: &mut Library) {
    let turns = table::<P, W>(&[(0.6, 0.8), (-0.28, 0.96)]);
    let x = numbers::<P, W>(&[1.0, 2.0, 3.0, 4.0, -5.0, 6.5, 7.0, -8.0, 9.0]);
    let turned = agrees::<RotateHalves<P, W>>(library, (&(), &turns, &x));
    let turn = |pair: usize, a: usize, b: usize| network::turn(turns.value()[pair], x[a], x[b]);
    let ((a0, b0), (a1, b1)) = (turn(0, 0, 2), turn(1, 1, 3));
    let ((a2, b2), (a3, b3)) = (turn(0, 4, 6), turn(1, 5, 7));
    assert_eq!(turned, [a0, a1, b0, b1, a2, a3, b2, b3, x[8]]);
    // A vector shorter than a head, and an empty table, leave it.
    let short = numbers::<P, W>(&[1.0, 2.0, 3.0]);
    assert_eq!(agrees::<RotateHalves<P, W>>(library, (&(), &turns, &short)), short);
    let none = table::<P, W>(&[]);
    assert_eq!(agrees::<RotateHalves<P, W>>(library, (&(), &none, &x)), x);
}

#[test]
fn a_rotation_by_halves_turns_entry_i_with_entry_i_plus_half_a_head() {
    let StandardLibrary { mut library, .. } = StandardLibrary::new();
    turns_by_halves::<53, 11>(&mut library);
    turns_by_halves::<24, 8>(&mut library);
}

#[test]
fn the_term_of_a_rotation_by_halves_leaves_what_has_no_turn() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let number = Single::from_f32;
    let store = library.store_mut();
    let format = Specified::value((), store);
    let short = components.model.bitnet.rotate_halves::<24, 8, 2, 3>();
    let applied = short
        .apply(&format, store)
        .apply_to([(number(0.6), number(0.8)), (number(1.0), number(0.0))], store)
        .apply_to([1.0, 2.0, 3.0].map(number), store);
    assert_eq!(applied.reference(), Ok(&[1.0, 2.0, 3.0].map(number)));
    assert_agrees(&mut library, &applied);
    let empty = components.model.bitnet.rotate_halves::<24, 8, 0, 3>();
    let store = library.store_mut();
    let format = Specified::value((), store);
    let applied = empty
        .apply(&format, store)
        .apply_to([], store)
        .apply_to([1.0, 2.0, 3.0].map(number), store);
    assert_eq!(applied.reference(), Ok(&[1.0, 2.0, 3.0].map(number)));
    assert_agrees(&mut library, &applied);
}
