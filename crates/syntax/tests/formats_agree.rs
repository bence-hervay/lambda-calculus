//! The same term, written in each format, must land on the same handle.

use lambda_syntax::de_bruijn::{self, IndexBase};
use lambda_syntax::{blc, named};
use lambda_term::TermStore;

/// A term in every format: named, de Bruijn (indices from one), and binary.
struct Sample {
    name: &'static str,
    named: &'static str,
    nameless: &'static str,
    binary: &'static str,
}

const SAMPLES: &[Sample] = &[
    Sample { name: "identity", named: "λx. x", nameless: "λ 1", binary: "0010" },
    Sample { name: "true / K", named: "λx y. x", nameless: "λ λ 2", binary: "0000110" },
    Sample { name: "false / zero", named: "λx y. y", nameless: "λ λ 1", binary: "000010" },
    Sample {
        name: "S",
        named: "λx y z. x z (y z)",
        nameless: "λ λ λ 3 1 (2 1)",
        binary: "00000001011110100111010",
    },
    Sample {
        name: "Church two",
        named: "λf x. f (f x)",
        nameless: "λ λ 2 (2 1)",
        binary: "0000011100111010",
    },
    Sample {
        name: "omega",
        named: "(λx. x x) (λx. x x)",
        nameless: "(λ 1 1) (λ 1 1)",
        binary: "010001101000011010",
    },
    Sample {
        name: "Y",
        named: "λf. (λx. f (x x)) (λx. f (x x))",
        nameless: "λ (λ 2 (1 1)) (λ 2 (1 1))",
        binary: "000100011100110100001110011010",
    },
    Sample {
        name: "pair",
        named: "λa b f. f a b",
        nameless: "λ λ λ 1 3 2",
        binary: "0000000101101110110",
    },
];

#[test]
fn every_format_denotes_the_same_term() {
    for sample in SAMPLES {
        let mut store = TermStore::new();
        let from_named = named::parse(sample.named, &mut store).unwrap();
        let from_nameless = de_bruijn::parse(sample.nameless, &mut store, IndexBase::One).unwrap();
        let bits = blc::Bits::from_text(sample.binary).unwrap();
        let from_binary = blc::decode(&bits, &mut store).unwrap();
        assert_eq!(from_named, from_nameless, "{}: named vs de Bruijn", sample.name);
        assert_eq!(from_named, from_binary, "{}: named vs binary", sample.name);
    }
}

#[test]
fn every_format_prints_the_canonical_text() {
    for sample in SAMPLES {
        let mut store = TermStore::new();
        let term = named::parse(sample.named, &mut store).unwrap();
        assert_eq!(
            de_bruijn::print(&store, term, IndexBase::One),
            sample.nameless,
            "{}",
            sample.name
        );
        assert_eq!(blc::encode(&store, term).to_text(), sample.binary, "{}", sample.name);
        let reparsed = named::parse(&named::print(&store, term), &mut store).unwrap();
        assert_eq!(reparsed, term, "{}", sample.name);
    }
}
