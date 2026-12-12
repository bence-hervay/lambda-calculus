//! Reading a case into a store.

use std::collections::HashMap;
use std::fmt;

use lambda_syntax::named::{self, ParseOptions};
use lambda_syntax::{LineNumber, SyntaxError, blc};
use lambda_term::{TermId, TermStore};

use super::{BlcCase, Case, Expectation, NamedCase, Written};

/// A case whose terms live in a store.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Decoded {
    /// The term to reduce.
    pub term: TermId,
    /// What reducing it is expected to lead to.
    pub expectation: Expectation<TermId>,
}

/// The parts of a case that are decoded separately.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CasePart {
    /// The definition with this name, which the case may refer to.
    Definition(String),
    /// The term to reduce.
    Term,
    /// The expected normal form.
    NormalForm,
}

/// Why a part of a case could not be decoded.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum DecodeCause {
    /// Text in the named notation that does not parse. The span counts from
    /// the start of that part's text.
    Named(SyntaxError),
    /// Bits that are not exactly one closed term.
    Blc(blc::DecodeError),
}

/// A case that could not be read into a store, and where the problem is.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CaseError {
    /// The name of the suite the case belongs to.
    pub suite: String,
    /// The name of the case.
    pub case: String,
    /// The line of its source on which the case starts.
    pub line: LineNumber,
    /// The part of the case that is malformed.
    pub part: CasePart,
    /// What is wrong with it.
    pub cause: DecodeCause,
}

impl fmt::Display for CasePart {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Definition(name) => write!(formatter, "definition `{name}`"),
            Self::Term => formatter.write_str("term"),
            Self::NormalForm => formatter.write_str("normal form"),
        }
    }
}

impl fmt::Display for DecodeCause {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Named(error) => error.fmt(formatter),
            Self::Blc(error) => error.fmt(formatter),
        }
    }
}

/// The suite's name, then the case and the problem, as a
/// [`SuiteError`](crate::SuiteError) starts with the suite's name.
impl fmt::Display for CaseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self { suite, case, line, part, cause } = self;
        write!(
            formatter,
            "{suite}: case `{case}` (line {line}): the {part} does not decode: {cause}"
        )
    }
}

impl std::error::Error for CaseError {}

impl Case {
    /// Reads the term and the expected normal form into `store`.
    ///
    /// Both land in the same store, so that comparing a result with the
    /// expectation is a comparison of handles.
    ///
    /// # Errors
    ///
    /// Fails if a part of the case is malformed. The readers of this crate
    /// check text in the named notation when they read it, so in practice
    /// only a case in binary lambda calculus, whose bits are taken on trust
    /// until this moment, can fail to decode.
    pub fn decode(&self, store: &mut TermStore) -> Result<Decoded, CaseError> {
        let decoded = match &self.written {
            Written::Named(case) => decode_named(case, store),
            Written::Blc(case) => decode_blc(case, store),
        };
        decoded.map_err(|(part, cause)| CaseError {
            suite: self.suite.to_string(),
            case: self.name.clone(),
            line: self.line,
            part,
            cause,
        })
    }
}

fn decode_named(
    case: &NamedCase,
    store: &mut TermStore,
) -> Result<Decoded, (CasePart, DecodeCause)> {
    let mut definitions: HashMap<&str, TermId> = HashMap::with_capacity(case.definitions.len());
    for definition in case.definitions.iter() {
        let options = ParseOptions { free_variables: &[], definitions: &definitions };
        let term = named::parse_with(&definition.source, store, options).map_err(|error| {
            (CasePart::Definition(definition.name.clone()), DecodeCause::Named(error))
        })?;
        definitions.insert(&definition.name, term);
    }
    let free_variables: Vec<&str> = case.free_variables.iter().map(String::as_str).collect();
    let options = ParseOptions { free_variables: &free_variables, definitions: &definitions };
    let term = named::parse_with(&case.term, store, options)
        .map_err(|error| (CasePart::Term, DecodeCause::Named(error)))?;
    let expectation = match &case.expectation {
        Expectation::NormalForm(normal_form) => Expectation::NormalForm(
            named::parse_with(normal_form, store, options)
                .map_err(|error| (CasePart::NormalForm, DecodeCause::Named(error)))?,
        ),
        Expectation::Diverges => Expectation::Diverges,
    };
    Ok(Decoded { term, expectation })
}

fn decode_blc(case: &BlcCase, store: &mut TermStore) -> Result<Decoded, (CasePart, DecodeCause)> {
    let term = blc::decode(&case.term, store)
        .map_err(|error| (CasePart::Term, DecodeCause::Blc(error)))?;
    let expectation = match &case.expectation {
        Expectation::NormalForm(normal_form) => Expectation::NormalForm(
            blc::decode(normal_form, store)
                .map_err(|error| (CasePart::NormalForm, DecodeCause::Blc(error)))?,
        ),
        Expectation::Diverges => Expectation::Diverges,
    };
    Ok(Decoded { term, expectation })
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use lambda_syntax::blc::{BitPosition, Bits, DecodeErrorKind};
    use lambda_syntax::{Span, SyntaxErrorKind};

    use super::*;
    use crate::case::Definition;

    fn bits(text: &str) -> Bits {
        Bits::from_text(text).expect("test bits are zeros and ones")
    }

    fn named_case(
        definitions: &[(&str, &str)],
        free_variables: &[&str],
        term: &str,
        expectation: Expectation<&str>,
    ) -> Case {
        let definitions: Vec<Definition> = definitions
            .iter()
            .map(|&(name, source)| Definition { name: name.into(), source: source.into() })
            .collect();
        let expectation = match expectation {
            Expectation::NormalForm(normal_form) => Expectation::NormalForm(normal_form.into()),
            Expectation::Diverges => Expectation::Diverges,
        };
        let case = NamedCase {
            definitions: Arc::from(definitions),
            free_variables: free_variables.iter().map(|&name| name.to_owned()).collect(),
            term: term.into(),
            expectation,
            marks: Vec::new(),
        };
        Case::named("examples".into(), "example".into(), LineNumber::new(7), case)
    }

    #[test]
    fn a_named_case_decodes_with_its_definitions_and_free_variables() {
        let case = named_case(
            &[("K", "λx y. x"), ("KK", "K K")],
            &["a", "b"],
            "KK a b",
            Expectation::NormalForm("λy. b"),
        );
        assert_eq!(case.name(), "example");
        assert_eq!(case.line(), LineNumber::new(7));
        assert_eq!(case.free_variables(), ["a", "b"]);
        assert!(!case.expects_divergence());

        let mut store = TermStore::new();
        let decoded = case.decode(&mut store).unwrap();
        let options = named::PrintOptions { free_variables: &["a", "b"], ..Default::default() };
        assert_eq!(
            named::print_with(&store, decoded.term, options),
            "(λc d. c) (λc d. c) a b",
            "definitions are spliced in"
        );
        let Expectation::NormalForm(normal_form) = decoded.expectation else {
            panic!("the case expects a normal form");
        };
        assert_eq!(named::print_with(&store, normal_form, options), "λc. b");
    }

    #[test]
    fn both_parts_land_in_the_callers_store_and_share_it() {
        let case = named_case(&[], &[], "λx. x", Expectation::NormalForm("λy. y"));
        let mut store = TermStore::new();
        let decoded = case.decode(&mut store).unwrap();
        assert_eq!(decoded.expectation, Expectation::NormalForm(decoded.term));
        let nodes = store.len();
        assert_eq!(case.decode(&mut store), Ok(decoded), "decoding again finds the same terms");
        assert_eq!(store.len(), nodes);
    }

    #[test]
    fn a_diverging_case_decodes_to_its_term_alone() {
        let case = named_case(&[], &[], "(λx. x x) (λx. x x)", Expectation::Diverges);
        assert!(case.expects_divergence());
        let mut store = TermStore::new();
        let decoded = case.decode(&mut store).unwrap();
        assert_eq!(decoded.expectation, Expectation::Diverges);
        assert_eq!(decoded.expectation.normal_form(), None);
        assert!(store.is_redex(decoded.term));
    }

    #[test]
    fn a_blc_case_decodes_both_fields() {
        // (λx. x) (λx. x)  and  λx. x
        let case = Case::blc(
            "suite".into(),
            "suite:3".into(),
            LineNumber::new(3),
            BlcCase {
                term: bits("0100100010"),
                expectation: Expectation::NormalForm(bits("0010")),
            },
        );
        assert_eq!(case.free_variables(), [] as [&str; 0]);
        assert!(!case.expects_divergence());
        let mut store = TermStore::new();
        let decoded = case.decode(&mut store).unwrap();
        assert_eq!(named::print(&store, decoded.term), "(λa. a) (λa. a)");
        let normal_form = *decoded.expectation.normal_form().unwrap();
        assert_eq!(named::print(&store, normal_form), "λa. a");
    }

    #[test]
    fn blc_that_does_not_decode_names_the_case_the_part_and_the_bit() {
        let incomplete = Case::blc(
            "suite".into(),
            "suite:12".into(),
            LineNumber::new(12),
            BlcCase { term: bits("0001"), expectation: Expectation::NormalForm(bits("0010")) },
        );
        let error = incomplete.decode(&mut TermStore::new()).unwrap_err();
        assert_eq!((error.suite.as_str(), error.case.as_str()), ("suite", "suite:12"));
        assert_eq!(error.line, LineNumber::new(12));
        assert_eq!(error.part, CasePart::Term);
        assert_eq!(
            error.cause,
            DecodeCause::Blc(blc::DecodeError {
                kind: DecodeErrorKind::UnexpectedEnd,
                position: BitPosition::new(4)
            })
        );
        assert_eq!(
            error.to_string(),
            "suite: case `suite:12` (line 12): the term does not decode: the term is incomplete at bit 4"
        );

        let open_normal_form = Case::blc(
            "suite".into(),
            "suite:13".into(),
            LineNumber::new(13),
            BlcCase { term: bits("0010"), expectation: Expectation::NormalForm(bits("00110")) },
        );
        let error = open_normal_form.decode(&mut TermStore::new()).unwrap_err();
        assert_eq!(error.part, CasePart::NormalForm);
        assert_eq!(
            error.to_string(),
            "suite: case `suite:13` (line 13): the normal form does not decode: \
             index 1 (zero-based) reaches past the 1 binder(s) in scope at bit 2"
        );

        let trailing = Case::blc(
            "suite".into(),
            "suite:14".into(),
            LineNumber::new(14),
            BlcCase { term: bits("00100"), expectation: Expectation::Diverges },
        );
        let error = trailing.decode(&mut TermStore::new()).unwrap_err();
        assert_eq!(
            error.cause,
            DecodeCause::Blc(blc::DecodeError {
                kind: DecodeErrorKind::TrailingBits,
                position: BitPosition::new(4)
            })
        );
    }

    #[test]
    fn malformed_named_text_names_the_part_it_is_in() {
        let unbound = SyntaxErrorKind::UnboundVariable("y".into());

        let case = named_case(&[("K", "λx. y")], &[], "K", Expectation::Diverges);
        let error = case.decode(&mut TermStore::new()).unwrap_err();
        assert_eq!(error.part, CasePart::Definition("K".into()));
        assert_eq!(
            error.cause,
            DecodeCause::Named(SyntaxError { kind: unbound.clone(), span: Span::new(5, 6) })
        );
        assert_eq!(
            error.to_string(),
            "examples: case `example` (line 7): the definition `K` does not decode: \
             unbound variable `y` at bytes 5..6"
        );

        let case = named_case(&[], &["x"], "x y", Expectation::Diverges);
        assert_eq!(case.decode(&mut TermStore::new()).unwrap_err().part, CasePart::Term);

        let case = named_case(&[], &["x"], "x", Expectation::NormalForm("y"));
        let error = case.decode(&mut TermStore::new()).unwrap_err();
        assert_eq!(error.part, CasePart::NormalForm);
        assert_eq!(
            error.cause,
            DecodeCause::Named(SyntaxError { kind: unbound, span: Span::new(0, 1) })
        );
    }
}
