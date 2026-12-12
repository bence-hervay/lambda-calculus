use std::cmp::Ordering;

use crate::library::Library;
use crate::testing::assert_agrees;
use crate::typed::Comparison;

const ALL: [Ordering; 3] = [Ordering::Less, Ordering::Equal, Ordering::Greater];

#[test]
fn the_constants_are_the_encoded_comparisons() {
    let (mut library, components) = Library::standard();
    let comparisons = components.logic.comparison;
    for (constant, value) in
        [comparisons.less(), comparisons.equal(), comparisons.greater()].iter().zip(ALL)
    {
        assert_eq!(constant.term(), library.encode::<Comparison>(&value));
        assert_eq!(*constant.reference().unwrap(), value);
    }
}

#[test]
fn every_question_has_the_right_answer_for_every_comparison() {
    let (mut library, components) = Library::standard();
    let comparisons = components.logic.comparison;
    for comparison in ALL {
        for (question, expected) in [
            (comparisons.is_less(), comparison == Ordering::Less),
            (comparisons.is_equal(), comparison == Ordering::Equal),
            (comparisons.is_greater(), comparison == Ordering::Greater),
            (comparisons.is_at_most(), comparison != Ordering::Greater),
            (comparisons.is_at_least(), comparison != Ordering::Less),
        ] {
            let answer = question.apply_to(comparison, library.store_mut());
            assert_eq!(*answer.reference().unwrap(), expected);
            assert_agrees(&mut library, &answer);
        }
    }
}

#[test]
fn reversing_exchanges_less_and_greater() {
    let (mut library, components) = Library::standard();
    let reverse = components.logic.comparison.reverse();
    for comparison in ALL {
        let reversed = reverse.apply_to(comparison, library.store_mut());
        assert_eq!(*reversed.reference().unwrap(), comparison.reverse());
        assert_agrees(&mut library, &reversed);
        let restored = reverse.apply(&reversed, library.store_mut());
        assert_eq!(*restored.reference().unwrap(), comparison);
        assert_agrees(&mut library, &restored);
    }
}
