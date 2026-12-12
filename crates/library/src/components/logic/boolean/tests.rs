use crate::StandardLibrary;
use crate::testing::{FUEL, assert_agrees};
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, Typed};

const BOTH: [bool; 2] = [false, true];

#[test]
fn the_constants_are_the_encoded_truth_values() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let booleans = components.logic.boolean;
    assert_eq!(booleans.truth().term(), library.encode::<Boolean>(&true));
    assert_eq!(booleans.falsity().term(), library.encode::<Boolean>(&false));
    assert!(*booleans.truth().reference().unwrap());
    assert!(!*booleans.falsity().reference().unwrap());
}

#[test]
fn the_connectives_have_their_truth_tables() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let booleans = components.logic.boolean;
    for p in BOTH {
        let negated = booleans.not().apply_to(p, library.store_mut());
        assert_eq!(*negated.reference().unwrap(), !p);
        assert_agrees(&mut library, &negated);
        for q in BOTH {
            for (connective, expected) in
                [(booleans.and(), p && q), (booleans.or(), p || q), (booleans.xor(), p != q)]
            {
                let store = library.store_mut();
                let result = connective.apply_to(p, store).apply_to(q, store);
                assert_eq!(*result.reference().unwrap(), expected);
                assert_agrees(&mut library, &result);
            }
        }
    }
}

#[test]
fn the_conditional_chooses_at_every_type() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let booleans = components.logic.boolean;
    for condition in BOTH {
        let store = library.store_mut();
        let number = booleans
            .conditional::<Binary>()
            .apply_to(condition, store)
            .apply_to(10, store)
            .apply_to(20, store);
        assert_eq!(*number.reference().unwrap(), if condition { 10 } else { 20 });
        assert_agrees(&mut library, &number);

        let store = library.store_mut();
        let flag = booleans
            .conditional::<Boolean>()
            .apply_to(condition, store)
            .apply_to(false, store)
            .apply_to(true, store);
        assert_agrees(&mut library, &flag);
    }
}

#[test]
fn the_branch_that_is_not_chosen_is_never_evaluated() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let diverging: Typed<Church> = Typed::assume(library.parse("(λx. x x) (λx. x x)").unwrap());
    let three = library.encode::<Church>(&3);
    let conditional = components.logic.boolean.conditional::<Church>().term();
    let truth = components.logic.boolean.truth().term();
    let falsity = components.logic.boolean.falsity().term();

    let store = library.store_mut();
    let first = conditional.apply(truth, store).apply(three, store).apply(diverging, store);
    let second = conditional.apply(falsity, store).apply(diverging, store).apply(three, store);
    assert_eq!(library.evaluate(first, FUEL), Ok(3));
    assert_eq!(library.evaluate(second, FUEL), Ok(3));
}
