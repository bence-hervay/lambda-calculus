use proptest::prelude::*;

use super::board::{Board, NotSquare, ParseBoardErrorKind};
use super::generate;
use super::grid::{Grid, sample_boards};
use crate::encoding::Encoding;
use crate::library::{EvaluateError, Library};
use crate::reference::Specified;
use crate::testing::{FUEL, agrees, assert_agrees};
use crate::typed::{Bits, Church, Function, Function2, List};
use crate::{DecodeStep, Found, StandardLibrary};

/// The type of `life_step`.
type Step = Specified<Function<Grid, Grid>>;

/// The type of `life_run`.
type Run = Specified<Function2<Church, Grid, Grid>>;

/// A board from its text, in a test.
fn board(text: &str) -> Board {
    text.parse().unwrap_or_else(|error| panic!("{text:?}: {error}"))
}

/// The two terms of one generation, by name.
fn steps(standard: &StandardLibrary) -> [(&'static str, Step); 2] {
    let life = standard.components.automaton.life;
    [("life_step", life.step()), ("life_step_small", life.step_small())]
}

/// The two terms of many generations, by name.
fn runs(standard: &StandardLibrary) -> [(&'static str, Run); 2] {
    let life = standard.components.automaton.life;
    [("life_run", life.run()), ("life_run_small", life.run_small())]
}

/// The board that `term` reduces to.
fn evaluate(library: &mut Library, term: &Specified<Grid>) -> Board {
    library.evaluate(term.term(), FUEL).unwrap_or_else(|error| panic!("{error}"))
}

/// Checks every term of the group on `board`: one generation, and the runs
/// of each number of generations up to `generations`, against the plain
/// simulator.
#[track_caller]
fn assert_simulates(board: &Board, generations: u64) {
    let mut standard = StandardLibrary::new();
    let value = Specified::<Grid>::value(board.clone(), standard.library.store_mut());
    for (_, step) in steps(&standard) {
        let next = step.apply(&value, standard.library.store_mut());
        assert_agrees(&mut standard.library, &next);
    }
    for (_, run) in runs(&standard) {
        for k in 0..=generations {
            let store = standard.library.store_mut();
            let later = run.apply_to(k, store).apply(&value, store);
            assert_agrees(&mut standard.library, &later);
        }
    }
}

#[test]
fn the_generated_columns_are_those_in_the_definitions() {
    let text = include_str!("definitions.lam");
    let begin = text.find(generate::BEGIN).expect("the definitions mark where the columns begin");
    let end = text.find(generate::END).expect("the definitions mark where the columns end");
    let region = &text[begin..end + generate::END.len() + 1];
    assert!(
        region == generate::columns(),
        "the generated region of definitions.lam is out of date: print \
         generate::columns() and put it between the markers"
    );
}

#[test]
fn still_lifes_stay_as_they_are() {
    let still = [
        "....\n.OO.\n.OO.\n....",
        "......\n..OO..\n.O..O.\n..OO..\n......\n......",
        "......\n..OO..\n.O..O.\n..O.O.\n...O..\n......",
        ".....\n.OO..\n.O.O.\n..O..\n.....",
        "OO\nOO",
    ];
    let mut standard = StandardLibrary::new();
    for text in still {
        let still = board(text);
        assert_eq!(still.next(), still, "{text:?} is a still life");
        let value = Specified::<Grid>::value(still.clone(), standard.library.store_mut());
        for (name, step) in steps(&standard) {
            let next = step.apply(&value, standard.library.store_mut());
            assert_eq!(evaluate(&mut standard.library, &next), still, "{name} on {text:?}");
        }
        for (name, run) in runs(&standard) {
            let store = standard.library.store_mut();
            let later = run.apply_to(7, store).apply(&value, store);
            assert_eq!(evaluate(&mut standard.library, &later), still, "{name} 7 on {text:?}");
        }
    }
}

#[test]
fn a_blinker_turns_back_every_second_generation() {
    let horizontal = board(".....\n.....\n.OOO.\n.....\n.....");
    let vertical = board(".....\n..O..\n..O..\n..O..\n.....");
    assert_eq!(horizontal.next(), vertical);
    let mut standard = StandardLibrary::new();
    let value = Specified::<Grid>::value(horizontal.clone(), standard.library.store_mut());
    for (name, run) in runs(&standard) {
        for generations in 0..=9 {
            let store = standard.library.store_mut();
            let later = run.apply_to(generations, store).apply(&value, store);
            let expected = if generations % 2 == 0 { &horizontal } else { &vertical };
            assert_eq!(&evaluate(&mut standard.library, &later), expected, "{name} {generations}");
        }
    }
}

#[test]
fn a_glider_crosses_the_board_and_becomes_a_block_at_the_corner() {
    // A glider heading down and right, on a board of six: it crosses in
    // steps of four generations and, at the dead edge, turns into a block.
    let glider = board(".O....\n..O...\nOOO...\n......\n......\n......");
    let moved = board("......\n..O...\n...O..\n.OOO..\n......\n......");
    assert_eq!(glider.after(4), moved);
    let block = board("......\n......\n......\n......\n....OO\n....OO");
    assert_eq!(glider.after(16), block);
    assert_eq!(block.next(), block);
    let mut standard = StandardLibrary::new();
    let value = Specified::<Grid>::value(glider, standard.library.store_mut());
    for (name, run) in runs(&standard) {
        for (generations, expected) in [(4, &moved), (16, &block), (21, &block)] {
            let store = standard.library.store_mut();
            let later = run.apply_to(generations, store).apply(&value, store);
            assert_eq!(&evaluate(&mut standard.library, &later), expected, "{name} {generations}");
        }
    }
}

#[test]
fn the_smallest_boards_have_their_next_generations() {
    for text in ["", ".", "O", "..\n..", "O.\n..", "OO\n.O", "OO\nOO"] {
        assert_simulates(&board(text), 3);
    }
    // Nothing lives on a board of one or two, unless it is the full board
    // of two, which is a block.
    assert_eq!(board("O").next(), board("."));
    assert_eq!(board("OO\n.O").next(), board("OO\nOO"));
}

#[test]
fn the_samples_of_the_grid_are_simulated() {
    for board in sample_boards() {
        assert_simulates(&board, 5);
    }
}

#[test]
fn a_board_whose_rows_differ_in_length_does_not_decode() {
    let mut library = Library::new();
    let rows = vec![vec![true, false], vec![true]];
    let ragged = <List<Bits>>::encode(&rows, library.store_mut()).term();
    let error = Grid::decode(library.store(), ragged).unwrap_err();
    assert_eq!(error.found, Found::Length { expected: 2, found: 1 });
    assert_eq!(error.path, [DecodeStep::Element(1)]);
    // Nor does a list of square rows of another number.
    let rows = vec![vec![true, false]];
    let wide = <List<Bits>>::encode(&rows, library.store_mut()).term();
    let error = Grid::decode(library.store(), wide).unwrap_err();
    assert_eq!(error.found, Found::Length { expected: 1, found: 2 });
    assert_eq!(error.path, [DecodeStep::Element(0)]);
}

#[test]
fn a_term_that_is_not_a_list_of_rows_says_where_it_went_wrong() {
    let mut library = Library::new();
    let store = library.store_mut();
    let row = Bits::encode(&vec![true], store).term();
    let variable = store.var(lambda_term::Index::ZERO);
    let identity = store.abs(variable);
    // A list cell whose tail is the identity: the error points past the
    // first row.
    let list = crate::encoding::list::CONSTRUCTORS.construct(1, &[row, identity], store);
    let error = Grid::decode(library.store(), list).unwrap_err();
    assert_eq!(error.found, Found::Binders { expected: 2, found: 1 });
    assert_eq!(error.path, [DecodeStep::Tail(1)]);
    // A list whose row is the identity points at the row.
    let store = library.store_mut();
    let nil = crate::encoding::list::CONSTRUCTORS.construct(0, &[], store);
    let list = crate::encoding::list::CONSTRUCTORS.construct(1, &[identity, nil], store);
    let error = Grid::decode(library.store(), list).unwrap_err();
    assert_eq!(error.path, [DecodeStep::Element(0)]);
}

#[test]
fn a_ragged_board_cannot_be_made() {
    assert_eq!(
        Board::new(vec![vec![true, true], vec![false]]),
        Err(NotSquare { rows: 2, row: 1, length: 1 })
    );
    assert_eq!(Board::new(vec![vec![true, true]]), Err(NotSquare { rows: 1, row: 0, length: 2 }));
    assert_eq!(Board::new(Vec::new()), Ok(Board::dead(0)));
    let error = NotSquare { rows: 2, row: 1, length: 1 };
    assert_eq!(error.to_string(), "row 1 has 1 cell(s), but a board of 2 row(s) is square");
}

#[test]
fn malformed_text_is_reported_where_it_is() {
    let error = "..\n.x\n".parse::<Board>().unwrap_err();
    assert_eq!((error.line, error.column, error.kind), (2, 2, ParseBoardErrorKind::NotACell('x')));
    assert_eq!(
        error.to_string(),
        "line 2, character 2: 'x' is not a cell; a dead cell is `.` and a live one `O` or `#`"
    );
    // A comment is skipped, but counts as a line.
    let error = "! two rows\nO.\nO\n".parse::<Board>().unwrap_err();
    let not_square = NotSquare { rows: 2, row: 1, length: 1 };
    assert_eq!((error.line, error.column), (3, 1));
    assert_eq!(error.kind, ParseBoardErrorKind::NotSquare(not_square));
    // Every row of the right length, but too few rows.
    let error = "OOO\nOOO\n".parse::<Board>().unwrap_err();
    assert_eq!(
        (error.line, error.kind),
        (1, ParseBoardErrorKind::NotSquare(NotSquare { rows: 2, row: 0, length: 3 }))
    );
    assert_eq!("".parse::<Board>(), Ok(Board::dead(0)));
}

#[test]
fn a_board_is_written_as_it_is_read() {
    let glider = board(".O.\n..#\nOOO");
    assert_eq!(glider.to_string(), ".O.\n..O\nOOO\n");
    assert_eq!(board(&glider.to_string()), glider);
    assert_eq!(glider.population(), 5);
    assert!(glider.is_alive(1, 2) && !glider.is_alive(1, 1));
    assert_eq!(Board::dead(2).with(0, 1, true), board(".O\n.."));
}

#[test]
#[should_panic(expected = "outside the board")]
fn a_cell_outside_the_board_is_a_broken_contract() {
    let _ = Board::dead(2).is_alive(2, 0);
}

#[test]
fn skipping_by_the_period_gives_the_board_of_every_generation() {
    let boards = [
        board("....\n.OO.\n.OO.\n...."),
        board(".....\n.....\n.OOO.\n.....\n....."),
        board(".O....\n..O...\nOOO...\n......\n......\n......"),
        board("O.O.\n.OO.\nOO..\n...O"),
        board(""),
    ];
    for start in boards {
        let mut current = start.clone();
        for generations in 0..40 {
            assert_eq!(start.after(generations), current, "{start} after {generations}");
            current = current.next();
        }
    }
    // Far beyond what can be stepped: a blinker is back every second
    // generation.
    let blinker = board(".....\n.....\n.OOO.\n.....\n.....");
    assert_eq!(blinker.after(u64::MAX - 1), blinker);
    assert_eq!(blinker.after(u64::MAX), blinker.next());
}

#[test]
fn a_ragged_board_given_anyway_ends_in_an_error() {
    // A ragged board is outside the type, and a term given one may make a
    // board that does not decode, or walk off the end of a row and never
    // stop: either way the evaluation fails, and never with a board.
    let mut standard = StandardLibrary::new();
    let store = standard.library.store_mut();
    let ragged = <List<Bits>>::encode(&vec![vec![true, true], vec![true]], store);
    let ragged: crate::typed::Typed<Grid> = crate::typed::Typed::assume(ragged.term());
    for (name, step) in steps(&standard) {
        let applied = step.term().apply(ragged, standard.library.store_mut());
        match standard.library.evaluate(applied, FUEL) {
            Err(EvaluateError::WrongShape { .. } | EvaluateError::Normalize(_)) => {}
            other => panic!("{name}: {other:?}"),
        }
    }
}

/// A board of side up to nine with cells of every density.
fn boards() -> impl Strategy<Value = Board> {
    (0_usize..=9, 0_u32..=4).prop_flat_map(|(side, density)| {
        proptest::collection::vec(proptest::bool::weighted(f64::from(density) / 4.0), side * side)
            .prop_map(move |cells| {
                let rows = if side == 0 {
                    Vec::new()
                } else {
                    cells.chunks(side).map(<[bool]>::to_vec).collect()
                };
                Board::new(rows).expect("square")
            })
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn random_boards_are_simulated_as_the_plain_simulator_does(
        board in boards(),
        generations in 0_u64..=6,
    ) {
        let mut standard = StandardLibrary::new();
        let value = Specified::<Grid>::value(board, standard.library.store_mut());
        for (_, step) in steps(&standard) {
            let next = step.apply(&value, standard.library.store_mut());
            agrees(&mut standard.library, &next)?;
        }
        for (_, run) in runs(&standard) {
            let store = standard.library.store_mut();
            let later = run.apply_to(generations, store).apply(&value, store);
            agrees(&mut standard.library, &later)?;
        }
    }
}
