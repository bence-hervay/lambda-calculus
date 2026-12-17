//! The tree of a diagram's lines, and the provenance of a step from one
//! tree to the next.

use super::*;

#[test]
fn every_position_has_its_own_lines_in_preorder() {
    let mut store = TermStore::new();
    for text in TERMS {
        let term = parse(text, &mut store).unwrap();
        let tree = tree(&store, term);
        let mut layouter = Layouter::new(Style::Standard);
        assert_eq!(tree.strokes().len() as u64, layouter.extent(&store, term).segments, "{text}");
        for (index, place) in tree.places().iter().enumerate() {
            let strokes = tree.strokes_of(Position(index as u32));
            assert!(strokes.iter().all(|stroke| stroke.position.index() == index));
            match place.shape {
                Shape::Var(_) => {
                    assert_eq!(strokes.len(), 1, "{text}");
                    assert_eq!(strokes[0].role, Role::VariableStem);
                    assert_eq!(strokes[0].rectangle.left, place.left as f64 + 1.0, "{text}");
                }
                Shape::Abs => {
                    assert_eq!(strokes.len(), 1);
                    assert_eq!(strokes[0].role, Role::AbstractionLine);
                    assert_eq!(strokes[0].rectangle.left, place.left as f64);
                    assert_eq!(strokes[0].rectangle.top, 2.0 * f64::from(place.depth));
                }
                Shape::App { argument } => {
                    assert_eq!(strokes.last().unwrap().role, Role::ApplicationLink);
                    assert!(argument.index() > index + 1);
                    assert_eq!(tree.place(Position(index as u32).next()).end, argument);
                }
            }
        }
        assert_eq!(tree.places()[0].end.index(), tree.places().len());
    }
}

#[test]
fn a_tree_past_its_limit_is_an_error_before_it_is_built() {
    let mut store = TermStore::new();
    let term = parse("λf x. f (f x)", &mut store).unwrap();
    let mut layouter = Layouter::new(Style::Standard);
    let error = Tree::new(&mut layouter, &store, term, TreeLimit::positions(6)).unwrap_err();
    assert_eq!(error, TreeError::TooLarge { positions: 7, limit: TreeLimit::positions(6) });
}

#[test]
fn a_picture_held_still_is_painted_exactly_as_the_diagram() {
    let mut store = TermStore::new();
    for text in TERMS {
        let term = parse(text, &mut store).unwrap();
        let tree = tree(&store, term);
        let colours = colours();
        let still = Tween::still(&tree, &resting(&colours, &tree), &colours);
        let mut inks = Vec::new();
        still.inks(0.5, &Timing::new(Motion { hold: 0.0, ..Motion::DEFAULT }), &mut inks);
        assert!(inks.iter().all(|ink| !ink.moving()));
        let printed = printed(&inks, tree.whole());
        assert_eq!(printed, draw(&store, term).unwrap().to_string(), "{text}");
    }
}

#[test]
fn a_step_sends_a_copy_of_its_argument_to_every_occurrence() {
    let mut store = TermStore::new();
    let term = parse("λz. (λx. x x) (λy. z y)", &mut store).unwrap();
    let step = step(&mut store, term);
    let (before, after) = (tree(&store, term), tree(&store, step.term));
    let provenance = Provenance::new(&before, &after, step.redex, step.contractum).unwrap();
    assert_eq!(
        (provenance.redex(), provenance.argument(), provenance.copies()),
        (Position(1), Position(6), 2)
    );
    let departures = provenance.departures();
    assert_eq!(departures[0], Departure::Context);
    assert_eq!(&departures[1..4], [Departure::Redex, Departure::Redex, Departure::Body]);
    assert_eq!(
        &departures[4..6],
        [Departure::Occurrence { copy: 0 }, Departure::Occurrence { copy: 1 }]
    );
    assert!(departures[6..].iter().all(|departure| *departure == Departure::Argument));
    let origin = |position, arrival| Origin { position: Position(position), arrival };
    let origins = provenance.origins();
    assert_eq!(origins[0], origin(0, Arrival::Context));
    assert_eq!(origins[1], origin(3, Arrival::Body));
    assert_eq!(origins[2], origin(6, Arrival::Copy { copy: 0 }));
    assert_eq!(origins[5], origin(9, Arrival::Copy { copy: 0 }));
    assert_eq!(origins[6], origin(6, Arrival::Copy { copy: 1 }));
    assert_eq!(origins[9], origin(9, Arrival::Copy { copy: 1 }));
}

#[test]
fn an_argument_with_no_occurrence_goes() {
    let mut store = TermStore::new();
    let term = parse("(λx. λy. y) (λw. w w)", &mut store).unwrap();
    let step = step(&mut store, term);
    let (before, after) = (tree(&store, term), tree(&store, step.term));
    let provenance = Provenance::new(&before, &after, step.redex, step.contractum).unwrap();
    assert_eq!(provenance.copies(), 0);
    assert_eq!(provenance.departures()[4..], [Departure::Argument; 4]);
    let arrivals: Vec<Arrival> = provenance.arrivals().collect();
    assert_eq!(arrivals, [Arrival::Body, Arrival::Body]);
}

#[test]
fn a_step_that_leaves_the_term_as_it_was_contracts_its_first_redex() {
    let mut store = TermStore::new();
    let term = parse("λz. z ((λx. x x) (λx. x x))", &mut store).unwrap();
    let step = step(&mut store, term);
    assert_eq!(step.term, term);
    let tree = tree(&store, term);
    let provenance = Provenance::new(&tree, &tree, step.redex, step.contractum).unwrap();
    assert_eq!((provenance.redex(), provenance.copies()), (Position(3), 2));
}

#[test]
fn trees_that_differ_outside_the_redex_have_no_provenance() {
    let mut store = TermStore::new();
    let term = parse("(λx. x) (λy. y)", &mut store).unwrap();
    let step = step(&mut store, term);
    let other = parse("λa b. a", &mut store).unwrap();
    let (before, after) = (tree(&store, term), tree(&store, other));
    assert!(Provenance::new(&before, &after, step.redex, step.contractum).is_err());
    let unrelated = parse("λq. q", &mut store).unwrap();
    assert_eq!(
        Provenance::new(&before, &tree(&store, step.term), unrelated, step.contractum).unwrap_err(),
        ProvenanceError::NoRedex
    );
}
