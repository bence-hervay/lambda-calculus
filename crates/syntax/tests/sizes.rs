//! The size of an output is known before the output exists: every format
//! says how long a term's text or encoding is, refuses to build one past a
//! limit, and can write one out without building it. None of that is
//! limited by the stack, and a shared term costs no more to measure than it
//! costs to store.

use lambda_syntax::blc::{self, BitLimit, EncodingTooLong};
use lambda_syntax::de_bruijn::{self, IndexBase};
use lambda_syntax::graph::{self, ByteLimit};
use lambda_syntax::{LambdaSymbol, TextLength, TextLimit, TextTooLong, named};
use lambda_term::testing::{doubled_term, with_small_stack};
use lambda_term::{Index, TermId, TermStore};

const NESTING: u32 = 200_000;

/// What a writing function hands to its writer.
fn written(write: impl FnOnce(&mut Vec<u8>) -> std::io::Result<()>) -> Vec<u8> {
    let mut bytes = Vec::new();
    write(&mut bytes).expect("writing to a vector cannot fail");
    bytes
}

/// Checks that each of the four formats measures `term` as long as it
/// builds it, writes what it builds, and builds it within exactly its
/// length and not within one less.
fn assert_every_format_knows_the_size(store: &TermStore, term: TermId) {
    let options = named::PrintOptions { free_variables: &["x"], lambda: LambdaSymbol::Backslash };
    let text = named::print_with(store, term, options);
    let length = text.len() as u64;
    assert_eq!(written(|writer| named::write_with(store, term, options, writer)), text.as_bytes());
    let exact = TextLimit::bytes(length);
    let short = TextLimit::bytes(length - 1);
    for limit in [TextLimit::UNLIMITED, exact, short] {
        let measured = named::printed_length_with(store, term, options, limit);
        assert_eq!(measured, TextLength::Exactly(length), "under a limit of {limit}");
    }
    assert_eq!(named::print_within_with(store, term, options, exact).as_ref(), Ok(&text));
    let refusal = TextTooLong { length: TextLength::Exactly(length), limit: short };
    assert_eq!(named::print_within_with(store, term, options, short), Err(refusal));
    assert_eq!(named::bounded_with(store, term, options, exact).to_string(), text);
    assert!(named::bounded_with(store, term, options, short).to_string().starts_with("a term of"));

    let base = IndexBase::One;
    let text = de_bruijn::print(store, term, base);
    let length = text.len() as u64;
    assert_eq!(de_bruijn::printed_length(store, term, base), length);
    assert_eq!(written(|writer| de_bruijn::write(store, term, base, writer)), text.as_bytes());
    assert_eq!(de_bruijn::print_within(store, term, base, TextLimit::bytes(length)), Ok(text));
    let short = TextLimit::bytes(length - 1);
    let refusal = TextTooLong { length: TextLength::Exactly(length), limit: short };
    assert_eq!(de_bruijn::print_within(store, term, base, short), Err(refusal));

    let bits = blc::encode(store, term);
    let length = bits.len() as u64;
    assert_eq!(blc::encoded_length(store, term), length);
    assert_eq!(written(|writer| blc::write(store, term, writer)), bits.as_bytes());
    assert_eq!(written(|writer| blc::write_text(store, term, writer)), bits.to_text().as_bytes());
    let short = BitLimit::bits(length - 1);
    assert_eq!(
        blc::encode_within(store, term, short),
        Err(EncodingTooLong { length, limit: short })
    );
    assert_eq!(blc::encode_within(store, term, BitLimit::bits(length)), Ok(bits));

    let bytes = graph::encode(store, term);
    let length = bytes.len() as u64;
    assert_eq!(graph::encoded_length(store, term), length);
    assert_eq!(written(|writer| graph::write(store, term, writer)), bytes);
    let short = ByteLimit::bytes(length - 1);
    assert_eq!(
        graph::encode_within(store, term, short),
        Err(graph::EncodingTooLong { length, limit: short })
    );
    assert_eq!(graph::encode_within(store, term, ByteLimit::bytes(length)), Ok(bytes));
}

#[test]
fn deeply_nested_abstractions_are_measured_and_written_by_every_format() {
    with_small_stack(|| {
        // Deep enough for names of one to six bytes, with a variable that
        // refers to the outermost binder and one that is free.
        let mut store = TermStore::new();
        let innermost = store.var(Index::ZERO);
        let outermost = store.var(Index::new(NESTING - 1));
        let free = store.var(Index::new(NESTING));
        let body = store.app_many(outermost, [free, innermost]);
        let term = store.abs_many(NESTING, body);
        assert_every_format_knows_the_size(&store, term);
    });
}

#[test]
fn deeply_nested_applications_are_measured_and_written_by_every_format() {
    with_small_stack(|| {
        // To the right, as in a Church numeral, and to the left, as in a
        // function of many arguments.
        let mut store = TermStore::new();
        let function = store.var(Index::new(1));
        let argument = store.var(Index::ZERO);
        let mut right = argument;
        let mut left = function;
        for _ in 0..NESTING {
            right = store.app(function, right);
            left = store.app(left, argument);
        }
        let numeral = store.abs_many(2, right);
        assert_every_format_knows_the_size(&store, numeral);
        let call = store.abs_many(2, left);
        assert_every_format_knows_the_size(&store, call);
    });
}

#[test]
fn deeply_nested_redexes_are_measured_and_written_by_every_format() {
    with_small_stack(|| {
        // (λ. (λ. (λ. … ) 0) 0) 0: abstractions in function position, each
        // in parentheses, nested deeper than the names of one length last.
        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let mut term = store.abs(variable);
        for _ in 0..NESTING / 4 {
            let applied = store.app(term, variable);
            term = store.abs(applied);
        }
        assert_every_format_knows_the_size(&store, term);
    });
}

#[test]
fn a_term_too_large_to_write_is_measured_and_refused_by_every_format() {
    with_small_stack(|| {
        // Under 30 binders, so that names are of two lengths: a variable
        // applied to itself, the result applied to itself, and so on 50
        // times. 81 nodes in the store, 2⁵⁰ variables written out.
        let mut store = TermStore::new();
        let variable = store.var(Index::new(29));
        let term = doubled_term(&mut store, variable, 50);
        let term = store.abs_many(30, term);
        let variables: u64 = 1 << 50;

        // One byte for each variable, a space between two, and parentheses
        // around every application but the first of each run; in front,
        // the lambda, 26 names of one byte and 4 of two, and the dot.
        let named_length = 3 * variables - 3 + (2 + 26 + 4 * 2 + 29 + 2);
        assert_eq!(
            named::printed_length(&store, term, TextLimit::DEFAULT),
            TextLength::Exactly(named_length)
        );
        let refusal =
            |length| TextTooLong { length: TextLength::Exactly(length), limit: TextLimit::DEFAULT };
        assert_eq!(
            named::print_within(&store, term, TextLimit::DEFAULT),
            Err(refusal(named_length))
        );
        assert_eq!(
            named::bounded(&store, term, TextLimit::DEFAULT).to_string(),
            format!("a term of {} nodes", 2 * variables - 1 + 30)
        );

        // The index 29 is two bytes, and every binder is `λ ` with a space.
        let nameless_length = 4 * variables - 3 + 30 * 3;
        assert_eq!(de_bruijn::printed_length(&store, term, IndexBase::Zero), nameless_length);
        assert_eq!(
            de_bruijn::print_within(&store, term, IndexBase::Zero, TextLimit::DEFAULT),
            Err(refusal(nameless_length))
        );

        // 30 ones and a zero for the variable, two bits for every other node.
        let bits = 31 * variables + 2 * (variables - 1) + 2 * 30;
        assert_eq!(blc::encoded_length(&store, term), bits);
        assert_eq!(
            blc::encode_within(&store, term, BitLimit::DEFAULT),
            Err(EncodingTooLong { length: bits, limit: BitLimit::DEFAULT })
        );

        // The graph is written whole: the count and the variable a byte
        // each, two bytes for each application and one for each binder.
        let bytes = graph::encode_within(&store, term, ByteLimit::DEFAULT).expect("small");
        assert_eq!(bytes.len(), 1 + 1 + 2 * 50 + 30);
        let options = graph::DecodeOptions::default();
        assert_eq!(graph::decode_with(&bytes, &mut store, options), Ok(term));
    });
}

#[test]
fn a_text_that_would_be_costly_to_measure_exactly_is_refused_with_a_bound() {
    // A tower of 2 602 binders that stands, as one shared subterm, under
    // each of 1 to 2 600 others: its names are of different lengths at
    // every depth, so its exact length takes millions of steps to find in a
    // term of under 8 000 nodes. A limit it exceeds anyway does not pay
    // for them.
    let mut store = TermStore::new();
    let variable = store.var(Index::ZERO);
    let tower = store.abs_many(2_602, variable);
    let mut term = store.abs(tower);
    for _ in 1..2_600 {
        let applied = store.app(term, tower);
        term = store.abs(applied);
    }
    let limit = TextLimit::bytes(1 << 20);
    let refused = named::print_within(&store, term, limit).map(|text| text.len());
    let Err(TextTooLong { length: TextLength::AtLeast(bound), limit: reported }) = refused else {
        panic!("the text is refused with a lower bound on its length: {refused:?}");
    };
    assert_eq!(reported, limit);
    // The bound is the text without its names. The innermost tower is
    // written in one run with the binder above it: a lambda, 2 602 spaces
    // between 2 603 binders, a dot and a space. Each of the 2 599 levels
    // above is `λx. (…) (λ… . x)`: 9 bytes and a tower of 2 605.
    assert_eq!(bound, (2 + 2_602 + 2) + 2_599 * (9 + 2_605));
    assert!(bound > limit.get());
    assert_eq!(named::printed_length(&store, term, limit), TextLength::AtLeast(bound));
    assert_eq!(
        named::bounded(&store, term, limit).to_string(),
        format!("a term of {} nodes", 2_600 * (2_602 + 1) + 2_600 + 2_599)
    );
    // Without names there is nothing costly, and the length is exact.
    let length = de_bruijn::printed_length(&store, term, IndexBase::Zero);
    let refusal = TextTooLong { length: TextLength::Exactly(length), limit };
    assert_eq!(de_bruijn::print_within(&store, term, IndexBase::Zero, limit), Err(refusal));
}
