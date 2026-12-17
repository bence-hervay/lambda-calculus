use super::*;

#[test]
fn xorshift_draws_the_states_of_marsaglias_example_seed() {
    let mut draws = Xorshift::new(88_172_645_463_325_252);
    let first: Vec<u64> = (0..4).map(|_| draws.next_u64()).collect();
    assert_eq!(
        first,
        [
            8_748_534_153_485_358_512,
            3_040_900_993_826_735_515,
            3_453_997_556_048_239_312,
            16_431_732_851_926_010_853,
        ]
    );
}

#[test]
fn xorshift_from_zero_draws_only_zeros() {
    let mut draws = Xorshift::new(0);
    assert!((0..8).all(|_| draws.next_u64() == 0));
}

#[test]
fn split_mix_draws_the_reference_sequences() {
    let mut draws = SplitMix64::new(0);
    let first: Vec<u64> = (0..4).map(|_| draws.next_u64()).collect();
    assert_eq!(
        first,
        [
            0xE220_A839_7B1D_CDAF,
            0x6E78_9E6A_A1B9_65F4,
            0x06C4_5D18_8009_454F,
            0xF88B_B8A8_724C_81EC
        ]
    );
    let mut draws = SplitMix64::new(1_234_567);
    let first: Vec<u64> = (0..3).map(|_| draws.next_u64()).collect();
    assert_eq!(
        first,
        [6_457_827_717_110_365_317, 3_203_168_211_198_807_973, 9_817_491_932_198_370_423]
    );
}

#[test]
fn a_unit_is_the_top_53_bits_of_a_draw_below_one() {
    let mut xorshift = Xorshift::new(88_172_645_463_325_252);
    let mut split_mix = SplitMix64::new(0);
    assert_eq!(xorshift.next_unit(), (8_748_534_153_485_358_512_u64 >> 11) as f64 / 2_f64.powi(53));
    assert_eq!(split_mix.next_unit(), (0xE220_A839_7B1D_CDAF_u64 >> 11) as f64 / 2_f64.powi(53));
    assert_eq!(unit_of(0), 0.0);
    assert_eq!(unit_of(u64::MAX), 1.0 - 2_f64.powi(-53));
}
