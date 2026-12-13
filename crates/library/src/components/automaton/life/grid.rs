//! The type of a board as a term, how a board is written and read back, and
//! the boards a component is checked on.

use lambda_term::{TermId, TermStore};

use super::board::Board;
use crate::encoding::list::{CELL, CONSTRUCTORS, EMPTY};
use crate::encoding::{DecodeError, DecodeStep, Encoding, Found};
use crate::reference::{Sampled, Specified};
use crate::typed::{Bits, List, Represented, Signature, TermType, Typed};

/// A square board of the Game of Life as a term: the [`List`] of its rows
/// from the top, each a string of [`Bits`] from the left, a one for a live
/// cell and a zero for a dead one. Every row has as many cells as there are
/// rows.
///
/// A row is read and dispatched on in one application: `λe z o. z rest` is
/// a dead cell followed by the rest of the row, `λe z o. o rest` a live
/// one, and `λe z o. e` the end. The native value is a [`Board`], which is
/// square by construction, so a board of rows of different lengths cannot
/// be written; a term that is one does not decode.
pub struct Grid(());

impl TermType for Grid {
    type Value = Board;

    fn signature() -> Signature {
        Signature::named("Grid")
    }
}

/// A grid is the list of its rows.
impl Represented for Grid {
    type Representation = List<Bits>;

    fn represent(board: Board) -> Vec<Vec<bool>> {
        board.to_rows()
    }
}

/// Written as the list of its rows; read back as one, after which every row
/// must be as long as the list ([`Found::Length`], at the row).
impl Encoding for Grid {
    fn encode(board: &Board, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(<List<Bits>>::encode(&board.to_rows(), store).term())
    }

    fn decode(store: &TermStore, term: TermId) -> Result<Board, DecodeError> {
        let mut rows = Vec::new();
        let mut terms = Vec::new();
        let mut fields = Vec::new();
        let mut rest = term;
        loop {
            let alternative = CONSTRUCTORS.inspect(store, rest, &mut fields).map_err(|found| {
                let error = DecodeError::new(Self::signature(), found, rest);
                if rows.is_empty() { error } else { error.within(DecodeStep::Tail(rows.len())) }
            })?;
            match (alternative, &fields[..]) {
                (EMPTY, []) => break,
                (CELL, &[row, tail]) => {
                    let position = rows.len();
                    let cells = Bits::decode(store, row)
                        .map_err(|error| error.within(DecodeStep::Element(position)))?;
                    rows.push(cells);
                    terms.push(row);
                    rest = tail;
                }
                _ => unreachable!("inspection checked the constructor against its field count"),
            }
        }
        Board::new(rows).map_err(|not_square| {
            let found =
                Found::Length { expected: not_square.rows as u64, found: not_square.length as u64 };
            DecodeError::new(Bits::signature(), found, terms[not_square.row])
                .within(DecodeStep::Element(not_square.row))
        })
    }
}

/// The boards of side zero, one and two, a blinker, a glider and two boards
/// of four with some of every neighbourhood.
impl Sampled for Grid {
    fn samples(store: &mut TermStore) -> Vec<Specified<Self>> {
        sample_boards().into_iter().map(|board| Specified::value(board, store)).collect()
    }
}

/// The boards of [`Grid`]'s samples.
pub(super) fn sample_boards() -> Vec<Board> {
    let texts = [
        "",
        ".",
        "O",
        "O.\nOO",
        ".O.\n.O.\n.O.",
        "O...\nOO.O\n..OO\nO.O.",
        ".O...\n..O..\nOOO..\n.....\n.....",
    ];
    texts.map(|text| text.parse().unwrap_or_else(|error| panic!("{text:?}: {error}"))).into()
}
