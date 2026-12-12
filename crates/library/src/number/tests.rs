use std::cmp::Ordering;

use proptest::prelude::*;

use super::*;

/// The natural number of a machine number.
fn natural(value: u128) -> Natural {
    Natural::from_u128(value)
}

/// The integer of a machine number.
fn integer(value: i128) -> Integer {
    Integer::from_sign_and_magnitude(value < 0, natural(value.unsigned_abs()))
}

/// Numbers of every length up to 64 bits, with the short ones as likely as
/// the long ones, so that sums and products stay within 128 bits.
fn word() -> impl Strategy<Value = u64> {
    (0_u32..=64, any::<u64>()).prop_map(|(bits, random)| match bits {
        0 => 0,
        bits => random >> (64 - bits),
    })
}

/// Signed numbers of every length up to 63 bits.
fn signed_word() -> impl Strategy<Value = i64> {
    (word(), any::<bool>()).prop_map(|(magnitude, negative)| {
        let magnitude = (magnitude >> 1) as i64;
        if negative { -magnitude } else { magnitude }
    })
}

mod naturals {
    use super::*;

    #[test]
    fn the_constants_are_what_they_say() {
        assert_eq!(Natural::zero(), natural(0));
        assert_eq!(Natural::one(), natural(1));
        assert_eq!(Natural::default(), Natural::zero());
        assert!(Natural::zero().is_zero());
        assert!(!Natural::one().is_zero());
        assert_eq!(Natural::from(7), natural(7));
        assert_eq!(Natural::from(u64::MAX), natural(u128::from(u64::MAX)));
    }

    #[test]
    fn a_number_converts_back_exactly_when_it_fits() {
        assert_eq!(u64::try_from(&natural(0)), Ok(0));
        assert_eq!(u64::try_from(&Natural::from(u64::MAX)), Ok(u64::MAX));
        assert_eq!(u32::try_from(Natural::from(u64::from(u32::MAX))), Ok(u32::MAX));
        assert_eq!(u128::try_from(&natural(u128::MAX)), Ok(u128::MAX));
        assert_eq!(usize::try_from(&natural(12)), Ok(12));
        let too_large = Natural::from(u64::MAX).successor();
        let error = u64::try_from(&too_large).unwrap_err();
        assert_eq!(error, DoesNotFit { target: "u64", bit_length: 65, negative: false });
        assert_eq!(error.to_string(), "a number of 65 bit(s) does not fit u64");
        assert_eq!(
            u32::try_from(&Natural::from(1 << 32)).unwrap_err(),
            DoesNotFit { target: "u32", bit_length: 33, negative: false }
        );
        assert!(u128::try_from(natural(u128::MAX).successor()).is_err());
    }

    #[test]
    fn bits_are_listed_from_the_least_significant_one() {
        assert_eq!(natural(0).bits().collect::<Vec<bool>>(), []);
        assert_eq!(natural(1).bits().collect::<Vec<bool>>(), [true]);
        assert_eq!(natural(6).bits().collect::<Vec<bool>>(), [false, true, true]);
        assert_eq!(natural(6).bits().rev().collect::<Vec<bool>>(), [true, true, false]);
        assert_eq!(natural(6).bits().len(), 3);
        assert_eq!(natural(0).bit_length(), 0);
        assert_eq!(natural(255).bit_length(), 8);
        assert_eq!(natural(256).bit_length(), 9);
        assert_eq!(natural(u128::MAX).successor().bit_length(), 129);
        assert!(natural(6).bit(1) && natural(6).bit(2));
        assert!(!natural(6).bit(0) && !natural(6).bit(3) && !natural(6).bit(1_000_000));
        assert!(natural(7).is_odd() && !natural(6).is_odd() && !natural(0).is_odd());
    }

    #[test]
    fn a_number_is_rebuilt_from_its_bits_whatever_zeros_follow() {
        assert_eq!(Natural::from_bits([]), natural(0));
        assert_eq!(Natural::from_bits([false, false, false]), natural(0));
        assert_eq!(Natural::from_bits([false, true, true]), natural(6));
        assert_eq!(Natural::from_bits([false, true, true, false, false]), natural(6));
        // Nine bits cross a byte.
        let nine = [true, false, false, false, false, false, false, false, true];
        assert_eq!(Natural::from_bits(nine), natural(257));
        let wide: Vec<bool> = (0..200).map(|position| position % 3 == 0).collect();
        let number = Natural::from_bits(wide.iter().copied());
        // The highest set position below 200 that is a multiple of 3 is 198.
        assert_eq!(number.bit_length(), 199);
        assert_eq!(number.bits().collect::<Vec<bool>>(), wide[..199]);
    }

    #[test]
    fn subtraction_stops_at_zero_or_says_that_it_would_not() {
        assert_eq!(natural(5).checked_subtract(&natural(3)), Some(natural(2)));
        assert_eq!(natural(5).checked_subtract(&natural(5)), Some(natural(0)));
        assert_eq!(natural(5).checked_subtract(&natural(6)), None);
        assert_eq!(natural(5).saturating_subtract(&natural(6)), natural(0));
        assert_eq!(natural(0).predecessor(), natural(0));
        assert_eq!(natural(1).predecessor(), natural(0));
        assert_eq!(natural(1 << 64).predecessor(), Natural::from(u64::MAX));
        assert_eq!(Natural::from(u64::MAX).successor(), natural(1 << 64));
    }

    #[test]
    fn division_by_zero_has_no_result() {
        assert_eq!(natural(7).divide(&natural(0)), None);
        assert_eq!(natural(0).divide(&natural(0)), None);
        assert_eq!(natural(7).divide(&natural(2)), Some((natural(3), natural(1))));
        assert_eq!(natural(0).divide(&natural(5)), Some((natural(0), natural(0))));
        assert_eq!(natural(4).divide(&natural(9)), Some((natural(0), natural(4))));
    }

    #[test]
    fn powers_and_shifts_go_beyond_machine_numbers() {
        assert_eq!(natural(3).power(0), natural(1));
        assert_eq!(natural(0).power(0), natural(1));
        assert_eq!(natural(0).power(5), natural(0));
        assert_eq!(natural(3).power(4), natural(81));
        let large = natural(2).power(200);
        assert_eq!(large.bit_length(), 201);
        assert_eq!(&large >> 199, natural(2));
        assert_eq!(natural(1) << 200, large);
        assert_eq!(&natural(5) << 0, natural(5));
        assert_eq!(natural(5) >> 1, natural(2));
        assert_eq!(natural(5) >> 64, natural(0));
        assert_eq!((&large + natural(7)).to_string().len(), 61);
    }

    #[test]
    fn sums_and_products_start_from_their_units() {
        let numbers = [natural(2), natural(3), natural(7)];
        assert_eq!(numbers.iter().sum::<Natural>(), natural(12));
        assert_eq!(numbers.iter().product::<Natural>(), natural(42));
        assert_eq!(numbers.clone().into_iter().sum::<Natural>(), natural(12));
        assert_eq!(numbers.into_iter().product::<Natural>(), natural(42));
        let none: [Natural; 0] = [];
        assert_eq!(none.iter().sum::<Natural>(), natural(0));
        assert_eq!(none.iter().product::<Natural>(), natural(1));
        let factorial: Natural = (1..=25_u64).map(Natural::from).product();
        assert_eq!(factorial.to_string(), "15511210043330985984000000");
    }

    #[test]
    fn a_number_prints_and_reads_as_its_decimal_digits() {
        assert_eq!(natural(0).to_string(), "0");
        assert_eq!(natural(u128::MAX).to_string(), u128::MAX.to_string());
        assert_eq!(format!("{:?}", natural(42)), "42");
        assert_eq!(format!("[{:>5}]", natural(42)), "[   42]");
        assert_eq!(format!("{:?}", vec![natural(1), natural(20)]), "[1, 20]");
        assert_eq!("0".parse(), Ok(natural(0)));
        assert_eq!("007".parse(), Ok(natural(7)));
        let digits = "123456789012345678901234567890123456789012345678901234567890";
        assert_eq!(digits.parse::<Natural>().unwrap().to_string(), digits);
    }

    #[test]
    fn text_that_is_not_a_natural_number_is_rejected() {
        for text in ["", " ", "-1", "+1", "1 ", " 1", "1_000", "0x10", "1.5", "one", "١٢"] {
            assert_eq!(
                text.parse::<Natural>(),
                Err(NotANumber { expected: "natural number", given: text.to_owned() }),
                "{text:?}"
            );
        }
        let error = "twelve".parse::<Natural>().unwrap_err();
        assert_eq!(error.to_string(), "\"twelve\" is not a natural number in decimal notation");
    }

    #[test]
    fn a_number_compares_with_a_machine_number_of_the_same_value() {
        assert_eq!(natural(12), 12);
        assert_ne!(natural(12), 13);
        assert_ne!(natural(1 << 64), 0);
    }

    proptest! {
        #[test]
        fn arithmetic_is_that_of_machine_numbers_where_those_can_follow(
            left in word(),
            right in word(),
        ) {
            let (wide_left, wide_right) = (u128::from(left), u128::from(right));
            let (a, b) = (Natural::from(left), Natural::from(right));
            prop_assert_eq!(&a + &b, natural(wide_left + wide_right));
            prop_assert_eq!(a.clone() + &b, natural(wide_left + wide_right));
            prop_assert_eq!(&a + b.clone(), natural(wide_left + wide_right));
            prop_assert_eq!(&a * &b, natural(wide_left * wide_right));
            prop_assert_eq!(a.clone() * b.clone(), natural(wide_left * wide_right));
            prop_assert_eq!(&a & &b, natural(wide_left & wide_right));
            prop_assert_eq!(&a | &b, natural(wide_left | wide_right));
            prop_assert_eq!(&a ^ &b, natural(wide_left ^ wide_right));
            prop_assert_eq!(a.cmp(&b), left.cmp(&right));
            prop_assert_eq!(a.saturating_subtract(&b), natural(wide_left.saturating_sub(wide_right)));
            prop_assert_eq!(
                a.checked_subtract(&b),
                wide_left.checked_sub(wide_right).map(natural)
            );
            prop_assert_eq!(
                a.divide(&b),
                (right != 0).then(|| (natural(wide_left / wide_right), natural(wide_left % wide_right)))
            );
            prop_assert_eq!(a.successor(), natural(wide_left + 1));
            prop_assert_eq!(a.predecessor(), natural(wide_left.saturating_sub(1)));
            prop_assert_eq!(a.is_odd(), left % 2 == 1);
            prop_assert_eq!(a.bit_length(), u64::from(64 - left.leading_zeros()));
            let mut sum = a.clone();
            sum += &b;
            sum += b.clone();
            prop_assert_eq!(sum, natural(wide_left + 2 * wide_right));
            let mut product = a.clone();
            product *= &b;
            prop_assert_eq!(&product, &natural(wide_left * wide_right));
            product *= natural(2);
            prop_assert_eq!(product, natural(wide_left * wide_right) + natural(wide_left * wide_right));
        }

        #[test]
        fn shifts_multiply_and_divide_by_powers_of_two(number in word(), places in 0_u64..64) {
            let wide = u128::from(number);
            prop_assert_eq!(Natural::from(number) << places, natural(wide << places));
            prop_assert_eq!(&Natural::from(number) >> places, natural(wide >> places));
        }

        #[test]
        fn a_number_is_the_sum_of_its_bits_and_reads_back_from_its_digits(
            high in any::<u128>(),
            low in any::<u128>(),
        ) {
            // A number of up to 256 bits.
            let number = (natural(high) << 128) + natural(low);
            prop_assert_eq!(Natural::from_bits(number.bits()), number.clone());
            let from_powers: Natural = number
                .bits()
                .enumerate()
                .filter(|(_, bit)| *bit)
                .map(|(position, _)| Natural::one() << position as u64)
                .sum();
            prop_assert_eq!(&from_powers, &number);
            prop_assert_eq!(number.to_string().parse::<Natural>(), Ok(number.clone()));
            // Division undoes multiplication, beyond the width of any word.
            let divisor = natural(low | 1);
            let (quotient, remainder) = number.divide(&divisor).unwrap();
            prop_assert!(remainder < divisor);
            prop_assert_eq!(quotient * divisor + remainder, number);
        }
    }
}

mod integers {
    use super::*;

    #[test]
    fn zero_has_no_sign() {
        assert_eq!(Integer::zero(), integer(0));
        assert_eq!(Integer::default(), Integer::zero());
        assert_eq!(Integer::from_sign_and_magnitude(true, natural(0)), Integer::zero());
        assert!(Integer::zero().is_zero());
        assert!(!Integer::zero().is_negative());
        assert_eq!(Integer::zero().sign(), Ordering::Equal);
        assert_eq!(-Integer::zero(), Integer::zero());
    }

    #[test]
    fn a_number_is_its_sign_and_its_magnitude() {
        let debt = Integer::from(-7);
        assert!(debt.is_negative() && !debt.is_zero());
        assert_eq!(debt.sign(), Ordering::Less);
        assert_eq!(debt.magnitude(), natural(7));
        let credit = Integer::from(natural(7));
        assert!(!credit.is_negative());
        assert_eq!(credit.sign(), Ordering::Greater);
        assert_eq!(credit.magnitude(), natural(7));
        assert_eq!(Integer::from_sign_and_magnitude(true, natural(7)), debt);
        assert_eq!(-&debt, credit);
        assert_eq!(Integer::from(i64::MIN).magnitude(), natural(1 << 63));
    }

    #[test]
    fn a_number_converts_back_exactly_when_it_fits() {
        assert_eq!(i64::try_from(&Integer::from(i64::MIN)), Ok(i64::MIN));
        assert_eq!(i64::try_from(Integer::from(i64::MAX)), Ok(i64::MAX));
        let too_large = Integer::from(i64::MAX) + Integer::from(1);
        assert_eq!(
            i64::try_from(&too_large),
            Err(DoesNotFit { target: "i64", bit_length: 64, negative: false })
        );
        let too_small = Integer::from(i64::MIN) - Integer::from(1);
        let error = i64::try_from(&too_small).unwrap_err();
        assert_eq!(error, DoesNotFit { target: "i64", bit_length: 64, negative: true });
        assert_eq!(error.to_string(), "a negative number of 64 bit(s) does not fit i64");
        assert_eq!(Natural::try_from(&Integer::from(5)), Ok(natural(5)));
        assert_eq!(Natural::try_from(&Integer::zero()), Ok(natural(0)));
        assert_eq!(
            Natural::try_from(&Integer::from(-5)),
            Err(DoesNotFit { target: "Natural", bit_length: 3, negative: true })
        );
    }

    #[test]
    fn a_number_prints_and_reads_with_its_sign() {
        assert_eq!(integer(-42).to_string(), "-42");
        assert_eq!(integer(42).to_string(), "42");
        assert_eq!(format!("{:?}", integer(-42)), "-42");
        assert_eq!(format!("[{:>5}]", integer(-42)), "[  -42]");
        assert_eq!("-42".parse(), Ok(integer(-42)));
        assert_eq!("42".parse(), Ok(integer(42)));
        assert_eq!("-0".parse(), Ok(integer(0)));
        assert_eq!(integer(i128::MIN).to_string(), i128::MIN.to_string());
        assert_eq!(integer(i128::MIN).to_string().parse(), Ok(integer(i128::MIN)));
    }

    #[test]
    fn text_that_is_not_a_whole_number_is_rejected() {
        for text in ["", "-", "--1", "+1", "1-", "- 1", "1.0", "minus one"] {
            assert_eq!(
                text.parse::<Integer>(),
                Err(NotANumber { expected: "whole number", given: text.to_owned() }),
                "{text:?}"
            );
        }
        let error = "--1".parse::<Integer>().unwrap_err();
        assert_eq!(error.to_string(), "\"--1\" is not a whole number in decimal notation");
    }

    #[test]
    fn a_number_compares_with_a_machine_number_of_the_same_value() {
        assert_eq!(integer(-12), -12);
        assert_ne!(integer(-12), 12);
        assert_eq!([integer(3), integer(-5)].into_iter().sum::<Integer>(), -2);
    }

    proptest! {
        #[test]
        fn arithmetic_is_that_of_machine_numbers_where_those_can_follow(
            left in signed_word(),
            right in signed_word(),
        ) {
            let (wide_left, wide_right) = (i128::from(left), i128::from(right));
            let (a, b) = (Integer::from(left), Integer::from(right));
            prop_assert_eq!(&a + &b, integer(wide_left + wide_right));
            prop_assert_eq!(&a - &b, integer(wide_left - wide_right));
            prop_assert_eq!(&a * &b, integer(wide_left * wide_right));
            prop_assert_eq!(a.clone() + b.clone(), integer(wide_left + wide_right));
            prop_assert_eq!(a.clone() - &b, integer(wide_left - wide_right));
            prop_assert_eq!(&a * b.clone(), integer(wide_left * wide_right));
            prop_assert_eq!(-&a, integer(-wide_left));
            prop_assert_eq!(a.cmp(&b), left.cmp(&right));
            prop_assert_eq!(a.sign(), left.cmp(&0));
            prop_assert_eq!(a.is_negative(), left < 0);
            prop_assert_eq!(a.magnitude(), natural(wide_left.unsigned_abs()));
            prop_assert_eq!(a.to_string().parse::<Integer>(), Ok(a.clone()));
            prop_assert_eq!(i64::try_from(&a), Ok(left));
        }
    }
}
