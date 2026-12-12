use crate::StandardLibrary;
use crate::library::Library;
use crate::number::Natural;
use crate::reference::{Checkable, Specified};
use crate::testing::FUEL;
use crate::typed::control::Force;
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, List, Optional, Pair, TermType, Typed};

/// `force value 7`, which is 7 if forcing the value comes to an end.
fn forced<S: TermType>(
    library: &mut Library,
    force: &Specified<Force<S>>,
    value: Typed<S>,
) -> Typed<Church> {
    let seven = library.encode::<Church>(&7).term();
    Typed::assume(library.store_mut().app_many(force.term().term(), [value.term(), seven]))
}

/// A term that has no normal form, typed as whatever is needed.
fn diverging<T: TermType>(library: &mut Library) -> Typed<T> {
    Typed::assume(library.parse("(λx. x x) (λx. x x)").unwrap())
}

#[test]
fn a_force_comes_back_with_what_follows_it() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let forces = components.control.force;
    let number = library.encode::<Binary>(&Natural::from(1_000_001));
    let result = forced(&mut library, &forces.binary(), number);
    assert_eq!(library.evaluate(result, FUEL), Ok(7));
    let truth = library.encode::<Boolean>(&true);
    let result = forced(&mut library, &forces.boolean(), truth);
    assert_eq!(library.evaluate(result, FUEL), Ok(7));
}

#[test]
fn forcing_a_numeral_evaluates_its_last_bit() {
    // 2 · (2 · Ω + 1): a numeral whose third bit never comes.
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let forces = components.control.force;
    let numerals = components.natural.binary;
    let top = diverging::<Binary>(&mut library);
    let store = library.store_mut();
    let middle = numerals.double_plus_one().term().apply(top, store);
    let number = numerals.double().term().apply(middle, store);
    // Nothing forced, nothing diverges; the bottom bit alone is there.
    let lazily = forced(&mut library, &forces.nothing(), number);
    assert_eq!(library.evaluate(lazily, FUEL), Ok(7));
    let odd = numerals.is_odd().term().apply(number, library.store_mut());
    assert_eq!(library.evaluate(odd, FUEL), Ok(false));
    // Forced to the end, it never comes back.
    let strictly = forced(&mut library, &forces.binary(), number);
    assert!(library.evaluate(strictly, FUEL).is_err());
}

#[test]
fn a_pair_is_forced_in_both_components_and_a_list_in_every_element() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let forces = components.control.force;
    let store = library.store_mut();
    let pair_force = forces.pair::<Binary, Boolean>().apply(&forces.binary(), store);
    let pair_force = pair_force.apply(&forces.boolean(), store);
    let pair_of_nothing = forces.pair::<Binary, Boolean>().apply(&forces.binary(), store);
    let pair_of_nothing = pair_of_nothing.apply(&forces.nothing(), store);
    let list_force = forces.list::<Binary>().apply(&forces.binary(), store);
    let optional_force = forces.optional::<Binary>().apply(&forces.binary(), store);

    let five = library.encode::<Binary>(&Natural::from(5));
    let bottom = diverging::<Boolean>(&mut library);
    let pair = components.data.pair.pair::<Binary, Boolean>().term();
    let store = library.store_mut();
    let half_defined: Typed<Pair<Binary, Boolean>> = pair.apply(five, store).apply(bottom, store);
    let result = forced(&mut library, &pair_force, half_defined);
    assert!(library.evaluate(result, FUEL).is_err(), "the second component is forced");
    let result = forced(&mut library, &pair_of_nothing, half_defined);
    assert_eq!(library.evaluate(result, FUEL), Ok(7), "the second component is left alone");

    // A list whose third element never comes, and one that never ends.
    let lists = components.data.list;
    let tail = library.encode::<List<Binary>>(&vec![Natural::from(1)]);
    let bottom = diverging::<Binary>(&mut library);
    let store = library.store_mut();
    let with_bottom = lists.cons().term().apply(bottom, store).apply(tail, store);
    let with_bottom = lists.cons().term().apply(five, store).apply(with_bottom, store);
    let result = forced(&mut library, &list_force, with_bottom);
    assert!(library.evaluate(result, FUEL).is_err(), "every element is forced");
    let fine = library.encode::<List<Binary>>(&vec![Natural::from(3); 50]);
    let result = forced(&mut library, &list_force, fine);
    assert_eq!(library.evaluate(result, FUEL), Ok(7));

    let some_bottom: Typed<Optional<Binary>> = {
        let bottom = diverging::<Binary>(&mut library);
        components.data.optional.some().term().apply(bottom, library.store_mut())
    };
    let result = forced(&mut library, &optional_force, some_bottom);
    assert!(library.evaluate(result, FUEL).is_err(), "the content is forced");
    let none = library.encode::<Optional<Binary>>(&None);
    let result = forced(&mut library, &optional_force, none);
    assert_eq!(library.evaluate(result, FUEL), Ok(7));
}

#[test]
fn every_force_agrees_with_its_reference_on_the_samples_of_its_type() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let forces = components.control.force;
    let store = library.store_mut();
    let pair = forces.pair::<Binary, Boolean>().apply(&forces.binary(), store);
    let pair = pair.apply(&forces.boolean(), store);
    let list = forces.list::<Binary>().apply(&forces.binary(), store);
    assert!(<Force<Pair<Binary, Boolean>>>::check(&pair, &mut library, FUEL).unwrap() > 0);
    assert!(<Force<List<Binary>>>::check(&list, &mut library, FUEL).unwrap() > 0);
}
