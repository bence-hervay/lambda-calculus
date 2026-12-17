use super::first_greatest;

#[test]
fn the_first_greatest_is_the_first_of_several_and_none_is_the_first_position() {
    assert_eq!(first_greatest(&[1, 3, 3, 2]), 1);
    assert_eq!(first_greatest(&[-5_i64]), 0);
    assert_eq!(first_greatest::<f32>(&[]), 0);
    assert_eq!(first_greatest(&[0.5_f64, -1.0, 2.0]), 2);
}
