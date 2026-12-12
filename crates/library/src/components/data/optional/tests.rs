use proptest::prelude::*;

use crate::StandardLibrary;
use crate::number::Natural;
use crate::reference::Specified;
use crate::testing::{agrees, assert_agrees};
use crate::typed::number::Binary;
use crate::typed::{Boolean, Church, Optional};

#[test]
fn nothing_is_the_encoded_empty_optional() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let none = components.data.optional.none::<Church>();
    assert_eq!(none.term(), library.encode::<Optional<Church>>(&None));
    assert_eq!(*none.reference().unwrap(), None);
    assert_agrees(&mut library, &none);
}

#[test]
fn an_optional_of_an_optional_keeps_its_levels_apart() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let optionals = components.data.optional;
    let store = library.store_mut();
    let inner_none = optionals.none::<Boolean>();
    let some_none = optionals.some::<Optional<Boolean>>().apply(&inner_none, store);
    assert_eq!(*some_none.reference().unwrap(), Some(None));
    let is_some = optionals.is_some().apply(&some_none, store);
    assert!(*is_some.reference().unwrap());
    assert_agrees(&mut library, &some_none);
    assert_agrees(&mut library, &is_some);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    #[test]
    fn optionals_agree_with_their_reference(
        content in proptest::option::of(any::<u64>()),
        default in any::<u64>(),
    ) {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let optionals = components.data.optional;
        let store = library.store_mut();
        let content = content.map(Natural::from);
        let optional = Specified::<Optional<Binary>>::value(content.clone(), store);
        let built = match content.clone() {
            Some(number) => optionals.some::<Binary>().apply_to(number, store),
            None => optionals.none::<Binary>(),
        };
        let is_some = optionals.is_some().apply(&optional, store);
        let unwrapped = optionals.unwrap_or().apply(&optional, store).apply_to(default, store);
        let mapped = optionals
            .map::<Binary, Binary>()
            .apply(&components.natural.binary.successor(), store)
            .apply(&optional, store);
        let tested = optionals
            .map::<Binary, Boolean>()
            .apply(&components.natural.binary.is_odd(), store)
            .apply(&optional, store);
        prop_assert_eq!(built.reference(), Ok(&content));
        prop_assert_eq!(mapped.reference(), Ok(&content.map(|number| number.successor())));
        agrees(&mut library, &built)?;
        agrees(&mut library, &is_some)?;
        agrees(&mut library, &unwrapped)?;
        agrees(&mut library, &mapped)?;
        agrees(&mut library, &tested)?;
    }
}
