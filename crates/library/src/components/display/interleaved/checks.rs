//! The terminals, pages and texts the components are checked on: the
//! tiny font of the text checks, on cells of three by two, one cycle a
//! pixel and two; and how a display is compared with its reference, by
//! the term the reference makes.

use std::rc::Rc;

use lambda_reduce::Fuel;
use lambda_term::{Depth, NodeLimit};

use super::super::grid::Shape;
use super::super::text::Leading;
use super::super::text::checks::{byte_strings, font};
use super::layout::Cycles;
use super::page::{InterleavedPage, InterleavedPageState};
use super::term::Interleaved;
use super::terminal::{InterleavedTerminal, InterleavedText};
use crate::cost::DEFAULT_NODE_LIMIT;
use crate::library::{EvaluateError, Library};
use crate::reference::{
    CheckOptions, Checkable, Disagreement, DisagreementKind, Specified, Supply, TermForm,
};
use crate::typed::{Byte, List};

/// Text of `columns` by `rows` cells in the font of the text checks, with
/// `leading`, on a display of `cycles` a pixel.
pub(super) fn text(columns: u32, rows: u32, leading: Leading, cycles: u32) -> Rc<InterleavedText> {
    let cycles = Cycles::new(cycles).expect("cycles");
    let cells = Shape { columns, rows };
    Rc::new(InterleavedText::new(Rc::new(font()), cells, leading, cycles).expect("a terminal"))
}

/// The terminal of `text`, in `library`'s store.
pub(super) fn terminal(
    text: &Rc<InterleavedText>,
    library: &mut Library,
) -> Specified<InterleavedTerminal> {
    text.term(library.store_mut(), DEFAULT_NODE_LIMIT).expect("a small terminal")
}

/// The texts the components are checked on: three cells by two with one
/// row of leading, at one cycle and two; one cell; and two by two with
/// none.
fn texts() -> [Rc<InterleavedText>; 4] {
    [
        text(3, 2, Leading(1), 1),
        text(3, 2, Leading(1), 2),
        text(1, 1, Leading(0), 1),
        text(2, 2, Leading(0), 1),
    ]
}

/// Every terminal of [`texts`].
pub(super) fn terminals(library: &mut Library) -> Supply<(Specified<InterleavedTerminal>,)> {
    Ok(texts().iter().map(|text| (terminal(text, library),)).collect())
}

/// The arguments `display_interleaved_append` is checked on.
type Appending =
    (Specified<InterleavedTerminal>, Specified<InterleavedPage>, Specified<List<Byte>>);

/// Pages of three cells by two at one cycle and two: empty, part of a row
/// written, a character pending and the last row reached, each with every
/// string.
pub(super) fn appends(library: &mut Library) -> Supply<Appending> {
    let mut supply = Vec::new();
    for text in &texts()[..2] {
        let term = terminal(text, library);
        let empty = InterleavedPageState::empty(text);
        for before in [&b""[..], b"ab", &[b'a', 0xE2], b"a\nbb"] {
            let page = empty.appended(text, before).expect("a page of the terminal");
            let page = Specified::value(page, library.store_mut());
            for bytes in byte_strings() {
                let bytes = Specified::value(bytes, library.store_mut());
                supply.push((term.clone(), page.clone(), bytes));
            }
        }
    }
    Ok(supply)
}

/// Every string on every terminal of [`texts`].
pub(super) fn shows(
    library: &mut Library,
) -> Supply<(Specified<InterleavedTerminal>, Specified<List<Byte>>)> {
    let mut supply = Vec::new();
    for text in &texts() {
        let term = terminal(text, library);
        for bytes in byte_strings() {
            supply.push((term.clone(), Specified::value(bytes, library.store_mut())));
        }
    }
    Ok(supply)
}

/// A display is compared with its reference by term: its normal form must
/// be the term the reference's [`Bits`](super::Bits) make, the same
/// [`TermId`](lambda_term::TermId). (It is not decoded, because one term
/// is the display of several layouts.)
impl Checkable for Interleaved {
    fn check_with(
        specified: &Specified<Self>,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<usize, Disagreement> {
        let term = specified.term().term();
        let disagreement = |kind| Disagreement { component: None, term, kind };
        let bits = specified
            .reference()
            .map_err(|overflow| disagreement(DisagreementKind::ReferenceOverflow(overflow)))?;
        let evaluated = match options.form {
            TermForm::Spliced => term,
            TermForm::Linked => {
                let free_depth = library.store().free_depth(term);
                if free_depth != Depth::ZERO {
                    return Err(disagreement(DisagreementKind::NotClosed { free_depth }));
                }
                library.link(term).term
            }
        };
        let normal = library.normalize(evaluated, fuel).map_err(|error| {
            disagreement(DisagreementKind::NoValue(Box::new(EvaluateError::Normalize(error))))
        })?;
        let expected = bits
            .term(library.store_mut(), NodeLimit::UNLIMITED)
            .expect("an unlimited display")
            .term();
        if normal.term == expected {
            Ok(1)
        } else {
            Err(disagreement(DisagreementKind::Different {
                computed: format!("the term {:?}", normal.term),
                reference: format!("{}, the term {expected:?}", bits.layout()),
            }))
        }
    }
}
