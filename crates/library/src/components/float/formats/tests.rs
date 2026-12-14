use crate::StandardLibrary;
use crate::components::ComponentGroup;
use crate::encoding::Encoding;
use crate::number::Floating;
use crate::number::float::testing::special_values;
use crate::testing::{FUEL, assert_agrees};
use crate::typed::{Float, FloatFormat};

#[test]
fn the_named_formats_are_their_parameters() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let formats = components.float.formats;
    assert_agrees(&mut library, &formats.float16());
    assert_agrees(&mut library, &formats.bfloat16());
    assert_agrees(&mut library, &formats.float32());
    assert_agrees(&mut library, &formats.float64());
    assert_agrees(&mut library, &formats.float8());
    // A format of other parameters is not the format of the type.
    let float32 = library.normalize(formats.float32().term().term(), FUEL).unwrap().term;
    let error = FloatFormat::<53, 11>::decode(library.store(), float32).unwrap_err();
    assert_eq!(
        error.to_string(),
        "expected a value of type `FloatFormat 53 11`, found the format of precision 24 and \
         exponent width 8, which the format does not allow"
    );
}

#[test]
fn signs_change_on_every_kind_of_number_but_the_nan() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let formats = components.float.formats;
    for number in special_values::<24, 8>() {
        let store = library.store_mut();
        let negated = formats.negate::<24, 8>().apply_to(number, store);
        let absolute = formats.absolute::<24, 8>().apply_to(number, store);
        let is_nan = formats.is_nan::<24, 8>().apply_to(number, store);
        assert_eq!(negated.reference(), Ok(&Floating::from_f32(-number.to_f32())));
        assert_eq!(absolute.reference(), Ok(&Floating::from_f32(number.to_f32().abs())));
        assert_eq!(is_nan.reference(), Ok(&number.to_f32().is_nan()));
        assert_agrees(&mut library, &negated);
        assert_agrees(&mut library, &absolute);
        assert_agrees(&mut library, &is_nan);
    }
}

#[test]
fn the_group_checks_at_every_format() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let formats = components.float.formats;
    for number in special_values::<11, 5>() {
        let negated = formats.negate::<11, 5>().apply_to(number, library.store_mut());
        assert_agrees(&mut library, &negated);
    }
    for number in special_values::<53, 11>() {
        let negated = formats.negate::<53, 11>().apply_to(number, library.store_mut());
        assert_agrees(&mut library, &negated);
    }
    assert!(formats.check(&mut library, FUEL).is_ok());
    let _ = Float::<8, 8>::encode(&Floating::ONE, library.store_mut());
}
