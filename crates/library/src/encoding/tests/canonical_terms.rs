use super::*;

#[test]
fn booleans() {
    assert_encodes_as::<Boolean>(true, "λa b. a");
    assert_encodes_as::<Boolean>(false, "λa b. b");
}

#[test]
fn comparisons() {
    assert_encodes_as::<Comparison>(Ordering::Less, "λl e g. l");
    assert_encodes_as::<Comparison>(Ordering::Equal, "λl e g. e");
    assert_encodes_as::<Comparison>(Ordering::Greater, "λl e g. g");
}

#[test]
fn church_numerals() {
    assert_encodes_as::<Church>(0, "λf x. x");
    assert_encodes_as::<Church>(1, "λf x. f x");
    assert_encodes_as::<Church>(4, "λf x. f (f (f (f x)))");
}

#[test]
fn binary_numerals_list_their_bits_from_the_least_significant() {
    assert_encodes_as::<Binary>(natural(0), "λe z o. e");
    assert_encodes_as::<Binary>(natural(1), "λe z o. o (λe z o. e)");
    assert_encodes_as::<Binary>(natural(2), "λe z o. z (λe z o. o (λe z o. e))");
    assert_encodes_as::<Binary>(natural(6), "λe z o. z (λe z o. o (λe z o. o (λe z o. e)))");
    assert_encodes_as::<Binary>(
        natural(13),
        "λe z o. o (λe z o. z (λe z o. o (λe z o. o (λe z o. e))))",
    );
}

#[test]
fn pairs_optionals_and_lists_nest() {
    assert_encodes_as::<Pair<Boolean, Church>>((true, 2), "λs. s (λa b. a) (λf x. f (f x))");
    assert_encodes_as::<Optional<Church>>(None, "λn s. n");
    assert_encodes_as::<Optional<Church>>(Some(1), "λn s. s (λf x. f x)");
    assert_encodes_as::<List<Boolean>>(vec![], "λn c. n");
    assert_encodes_as::<List<Boolean>>(
        vec![true, false],
        "λn c. c (λa b. a) (λn c. c (λa b. b) (λn c. n))",
    );
    assert_encodes_as::<List<Pair<Binary, Optional<Boolean>>>>(
        vec![(natural(1), Some(false)), (natural(0), None)],
        "λn c. c (λs. s (λe z o. o (λe z o. e)) (λn s. s (λa b. b)))
                  (λn c. c (λs. s (λe z o. e) (λn s. n)) (λn c. n))",
    );
}

#[test]
fn one_term_can_be_the_value_of_several_types() {
    // The calculus is untyped: only the handle says which value is meant.
    let mut store = TermStore::new();
    let falsity = Boolean::encode(&false, &mut store).term();
    assert_eq!(Church::encode(&0, &mut store).term(), falsity);
    let truth = Boolean::encode(&true, &mut store).term();
    assert_eq!(<List<Church>>::encode(&vec![], &mut store).term(), truth);
    assert_eq!(<Optional<Binary>>::encode(&None, &mut store).term(), truth);
    assert_eq!(Church::decode(&store, falsity), Ok(0));
    assert_eq!(<List<Binary>>::decode(&store, truth), Ok(vec![]));
}

#[test]
fn handles_encode_and_decode_through_their_type() {
    let mut store = TermStore::new();
    let six: Typed<Binary> = Typed::encode(&natural(6), &mut store);
    assert_eq!(six.decode(&store), Ok(natural(6)));
    let list: Typed<List<Church>> = Typed::encode(&vec![3, 0], &mut store);
    assert_eq!(list.decode(&store), Ok(vec![3, 0]));
}
