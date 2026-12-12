use proptest::prelude::*;

use crate::StandardLibrary;
use crate::number::Natural;
use crate::testing::{FUEL, agrees, assert_agrees};
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, List, Pair, Typed};

#[test]
fn a_pair_gives_back_what_it_was_built_from() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let pairs = components.data.pair;
    let store = library.store_mut();
    let pair = pairs.pair::<Church, Boolean>().apply_to(3, store).apply_to(true, store);
    assert_eq!(*pair.reference().unwrap(), (3, true));
    let first = pairs.first().apply(&pair, store);
    let second = pairs.second().apply(&pair, store);
    let swapped = pairs.swap().apply(&pair, store);
    assert_eq!((*first.reference().unwrap(), *second.reference().unwrap()), (3, true));
    assert_eq!(*swapped.reference().unwrap(), (true, 3));
    assert_agrees(&mut library, &pair);
    assert_agrees(&mut library, &first);
    assert_agrees(&mut library, &second);
    assert_agrees(&mut library, &swapped);
}

#[test]
fn a_projection_does_not_evaluate_the_other_component() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let diverging: Typed<Boolean> = Typed::assume(library.parse("(λx. x x) (λx. x x)").unwrap());
    let five = library.encode::<Binary>(&Natural::from(5));
    let store = library.store_mut();
    let pair = components.data.pair.pair().term().apply(five, store).apply(diverging, store);
    let first = components.data.pair.first().term().apply(pair, store);
    assert_eq!(library.evaluate(first, FUEL), Ok(Natural::from(5)));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn pairs_of_any_values_agree_with_their_reference(
        number in any::<u64>(),
        list in proptest::collection::vec(any::<bool>(), 0..5),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let pairs = components.data.pair;
        let store = library.store_mut();
        let pair =
            pairs.pair::<Binary, List<Boolean>>().apply_to(number, store).apply_to(list, store);
        let nested = pairs.pair::<Pair<Binary, List<Boolean>>, Binary>()
            .apply(&pair, store)
            .apply_to(number / 2, store);
        let outer = pairs.first().apply(&nested, store);
        let inner = pairs.second().apply(&outer, store);
        let swapped = pairs.swap().apply(&pair, store);
        let twice_swapped = pairs.swap().apply(&swapped, store);
        agrees(&mut library, &pair)?;
        agrees(&mut library, &nested)?;
        agrees(&mut library, &inner)?;
        agrees(&mut library, &twice_swapped)?;
        prop_assert_eq!(twice_swapped.reference(), pair.reference());
    }
}
