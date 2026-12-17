use super::*;

#[test]
fn the_specification_writes_the_textbook_terms() {
    let mut store = TermStore::new();
    for (tree, source) in [
        (specification::boolean(true), "λa b. a"),
        (specification::boolean(false), "λa b. b"),
        (specification::comparison(Ordering::Equal), "λl e g. e"),
        (specification::church(0), "λf x. x"),
        (specification::church(3), "λf x. f (f (f x))"),
        (specification::binary(&natural(0)), "λe z o. e"),
        (specification::binary(&natural(6)), "λe z o. z (λe z o. o (λe z o. o (λe z o. e)))"),
        (specification::word(&natural(1), 2), "λe z o. o (λe z o. z (λe z o. e))"),
        (specification::signed(&crate::number::Integer::from(0)), "λz p n. z"),
        (
            specification::signed(&crate::number::Integer::from(-1)),
            "λz p n. n (λe z o. o (λe z o. e))",
        ),
        (
            specification::pair(specification::boolean(true), specification::church(1)),
            "λs. s (λa b. a) (λf x. f x)",
        ),
        (specification::optional(None), "λn s. n"),
        (specification::optional(Some(specification::church(0))), "λn s. s (λf x. x)"),
        (specification::list(&[]), "λn c. n"),
        (
            specification::list(&[specification::boolean(true), specification::boolean(false)]),
            "λn c. c (λa b. a) (λn c. c (λa b. b) (λn c. n))",
        ),
    ] {
        let expected = parse(&mut store, source);
        assert_eq!(store.insert_tree(&tree), expected, "{source}");
    }
}
