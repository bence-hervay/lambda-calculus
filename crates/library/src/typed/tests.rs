use std::rc::Rc;

use super::number::Binary;
use super::*;
use crate::number::{Integer, Natural};

#[test]
fn markers_take_no_space() {
    assert_eq!(size_of::<Boolean>(), 0);
    assert_eq!(size_of::<Comparison>(), 0);
    assert_eq!(size_of::<Church>(), 0);
    assert_eq!(size_of::<Binary>(), 0);
    assert_eq!(size_of::<Bits>(), 0);
    assert_eq!(size_of::<super::Binary>(), 0);
    assert_eq!(size_of::<Pair<Church, List<Binary>>>(), 0);
    assert_eq!(size_of::<List<Optional<Boolean>>>(), 0);
    assert_eq!(size_of::<Vector<Binary, 1000>>(), 0);
    assert_eq!(size_of::<Matrix<Binary, 16, 16>>(), 0);
    assert_eq!(size_of::<Function<Binary, Function<Binary, Binary>>>(), 0);
    assert_eq!(size_of::<Parameter<'A'>>(), 0);
    assert_eq!(size_of::<Word<64>>(), 0);
    assert_eq!(size_of::<Signed>(), 0);
    assert_eq!(size_of::<Fixed<16>>(), 0);
}

#[test]
fn every_marker_describes_itself() {
    let named = Signature::named;
    assert_eq!(Boolean::signature(), named("Boolean"));
    assert_eq!(Comparison::signature(), named("Comparison"));
    assert_eq!(Church::signature(), named("Church"));
    assert_eq!(Binary::signature(), named("Binary"));
    assert_eq!(Bits::signature(), named("Bits"));
    // The 64-bit view is a view of the same type of term.
    assert_eq!(super::Binary::signature(), Binary::signature());
    assert_eq!(
        <Pair<Church, Binary>>::signature(),
        Signature::data("Pair", [named("Church").into(), named("Binary").into()])
    );
    assert_eq!(<List<Boolean>>::signature(), Signature::data("List", [named("Boolean").into()]));
    assert_eq!(
        <Optional<Church>>::signature(),
        Signature::data("Optional", [named("Church").into()])
    );
    assert_eq!(
        <Vector<Church, 3>>::signature(),
        Signature::data("Vector", [named("Church").into(), SignatureArgument::Size(3)])
    );
    assert_eq!(Signed::signature(), named("Signed"));
    assert_eq!(<Word<8>>::signature(), Signature::data("Word", [SignatureArgument::Size(8)]));
    assert_eq!(<Fixed<16>>::signature(), Signature::data("Fixed", [SignatureArgument::Size(16)]));
    assert_eq!(
        <Function<Binary, Boolean>>::signature(),
        Signature::function(named("Binary"), named("Boolean"))
    );
    assert_eq!(
        <Parameter<'T'>>::signature(),
        Signature::Parameter(ParameterName::new('T').unwrap())
    );
}

#[test]
fn values_compose_like_the_markers_do() {
    fn value_of<T: TermType>(value: T::Value) -> T::Value {
        value
    }
    let rows: <List<Pair<Church, Optional<Boolean>>> as TermType>::Value =
        vec![(3, Some(true)), (0, None)];
    assert_eq!(value_of::<List<Pair<Church, Optional<Boolean>>>>(rows.clone()), rows);
    let double: NativeFunction<Church, Church> = Rc::new(|number| Ok(number * 2));
    assert_eq!(value_of::<Function<Church, Church>>(double)(21), Ok(42));
    let grid: <Matrix<Boolean, 2, 3> as TermType>::Value = [[true, false, true], [false; 3]];
    assert_eq!(value_of::<Matrix<Boolean, 2, 3>>(grid), grid);
    let wide: <Binary as TermType>::Value = Natural::from(u64::MAX).successor();
    assert_eq!(value_of::<Binary>(wide.clone()), wide);
}

#[test]
fn a_represented_value_is_a_value_of_its_representation() {
    assert_eq!(<Vector<Church, 3>>::represent([1, 2, 3]), vec![1, 2, 3]);
    assert_eq!(<Vector<Church, 0>>::represent([]), Vec::<u64>::new());
    assert_eq!(<Matrix<Boolean, 2, 1>>::represent([[true], [false]]), vec![[true], [false]]);
    assert_eq!(Binary::represent(Natural::from(6)), vec![false, true, true]);
    assert_eq!(Binary::represent(Natural::zero()), Vec::<bool>::new());
    // A word keeps the zeros on top; a fixed-point number is its integer.
    assert_eq!(<Word<4>>::represent(Natural::from(6)), vec![false, true, true, false]);
    assert_eq!(<Word<0>>::represent(Natural::zero()), Vec::<bool>::new());
    assert_eq!(<Fixed<8>>::represent(Integer::from(-384)), Integer::from(-384));
}

#[test]
#[should_panic(expected = "a word of 4 bit(s) holds the numbers below 2^4")]
fn a_word_does_not_represent_a_number_it_cannot_hold() {
    let _ = <Word<4>>::represent(Natural::from(16));
}
