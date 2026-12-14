use super::{TABLE, exp};
use crate::number::float::Floating;
use crate::number::float::exponential::correct;

type Small = Floating<4, 4>;

#[test]
fn every_entry_of_the_table_is_the_correctly_rounded_exponential() {
    for bits in 0..256_u64 {
        let x = Small::from_bits(bits).expect("eight bits");
        assert_eq!(
            exp(x),
            correct::exp(x),
            "e^{x:?}, entry {bits:#04x}: {:#04x}",
            TABLE[bits as usize]
        );
    }
}

#[test]
fn the_edges_give_what_the_standard_asks() {
    let number = |value: f64| Floating::<53, 11>::from_f64(value).convert::<4, 4>();
    assert_eq!(exp(Small::ZERO), Small::ONE);
    assert_eq!(exp(Small::NEGATIVE_ZERO), Small::ONE);
    assert_eq!(exp(Small::INFINITY), Small::INFINITY);
    assert_eq!(exp(Small::NEGATIVE_INFINITY), Small::ZERO);
    assert_eq!(exp(Small::NAN), Small::NAN);
    assert_eq!(exp(Small::MAX), Small::INFINITY);
    assert_eq!(exp(-Small::MAX), Small::ZERO);
    assert_eq!(exp(Small::MIN_SUBNORMAL), Small::ONE);
    assert_eq!(exp(number(5.5)), Small::MAX);
    assert_eq!(exp(number(6.0)), Small::INFINITY);
    assert_eq!(exp(number(-6.5)), Small::MIN_SUBNORMAL);
    assert_eq!(exp(number(-7.0)), Small::ZERO);
    assert_eq!(exp(number(1.0)), number(2.75));
    assert_eq!(exp(number(-1.0)), number(0.375));
}
