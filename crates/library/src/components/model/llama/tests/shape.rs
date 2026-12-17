//! The shape of a model: its sizes and what they must satisfy.

use super::*;

#[test]
fn stories260k_has_heads_of_eight_in_groups_of_two() {
    let shape = Shape::new(STORIES).expect("a shape");
    assert_eq!((shape.head_width(), shape.pairs(), shape.key_value_width()), (8, 4, 32));
    assert_eq!(shape.group(), 2);
}

#[test]
fn every_size_of_zero_is_named_in_its_error() {
    for size in Size::ALL {
        let mut sizes = STORIES;
        match size {
            Size::Width => sizes.width = 0,
            Size::Hidden => sizes.hidden = 0,
            Size::Layers => sizes.layers = 0,
            Size::Heads => sizes.heads = 0,
            Size::KeyValueHeads => sizes.key_value_heads = 0,
            Size::Vocabulary => sizes.vocabulary = 0,
            Size::Context => sizes.context = 0,
        }
        let error = Shape::new(sizes).expect_err("a size of zero");
        assert_eq!(error, ShapeError::Zero { size });
        assert!(error.to_string().contains(size.name()), "{error}");
    }
}

#[test]
fn sizes_that_do_not_divide_each_other_are_refused() {
    let heads = Shape::new(Sizes { heads: 6, ..STORIES });
    assert_eq!(heads, Err(ShapeError::HeadsDoNotDivideWidth { width: 64, heads: 6 }));
    let groups = Shape::new(Sizes { key_value_heads: 3, ..STORIES });
    assert_eq!(
        groups,
        Err(ShapeError::KeyValueHeadsDoNotDivideHeads { heads: 8, key_value_heads: 3 })
    );
    let odd = Shape::new(Sizes { width: 24, ..STORIES });
    assert_eq!(odd, Err(ShapeError::OddHeadWidth { head_width: 3 }));
}
