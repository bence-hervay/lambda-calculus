use lambda_diagram::{Layouter, PixelLimit, Style, draw};
use lambda_syntax::named::parse;
use lambda_term::{Node, TermStore};

use super::*;

/// The lit pixels of a picture, as a bitmap prints them: `#` and `.`.
fn printed(picture: &Picture) -> String {
    let mut rows = vec![vec!['.'; picture.width() as usize]; picture.height() as usize];
    for run in picture.runs() {
        for column in run.start..run.end {
            rows[run.row as usize][column as usize] = '#';
        }
    }
    rows.into_iter().map(|row| row.into_iter().collect::<String>() + "\n").collect()
}

#[test]
fn the_runs_light_exactly_the_pixels_of_the_diagram() {
    let mut store = TermStore::new();
    for text in ["λx. x", "λf x. f (f x)", "(λx. x x) (λy. y)", "λa b c. a (b c) (λd. d a)"] {
        let term = parse(text, &mut store).unwrap();
        let mut layouter = Layouter::new(Style::Standard);
        let picture = Picture::new(&mut layouter, &store, term, &[], PixelLimit::DEFAULT).unwrap();
        assert_eq!(printed(&picture), draw(&store, term).unwrap().to_string(), "{text}");
        assert!(picture.runs().iter().all(|run| run.arrival == Label::PLAIN));
    }
}

#[test]
fn a_paint_labels_its_occurrence_and_nothing_around_it() {
    let mut store = TermStore::new();
    let term = parse("λa. (λx. x) a ((λx. x) a)", &mut store).unwrap();
    let identity = parse("λx. x", &mut store).unwrap();
    let mut layouter = Layouter::new(Style::Standard);
    let paint = |occurrences| Paint {
        root: identity,
        occurrences,
        label: Label::mark(0),
        labelling: Labelling::Both,
    };
    let every = Picture::new(
        &mut layouter,
        &store,
        term,
        &[paint(Occurrences::Every)],
        PixelLimit::DEFAULT,
    )
    .unwrap();
    let marked: u64 = every
        .runs()
        .iter()
        .filter(|run| run.departure == Label::mark(0))
        .map(|run| u64::from(run.end - run.start))
        .sum();
    // Each λx. x is a line of three pixels and a stem of two below it.
    let alone = draw(&store, identity).unwrap();
    let lit_alone = alone.to_string().matches('#').count() as u64;
    assert_eq!(marked, 2 * lit_alone);
    let first = Picture::new(
        &mut layouter,
        &store,
        term,
        &[paint(Occurrences::At(0))],
        PixelLimit::DEFAULT,
    )
    .unwrap();
    let first_marked: u64 = first
        .runs()
        .iter()
        .filter(|run| run.departure == Label::mark(0))
        .map(|run| u64::from(run.end - run.start))
        .sum();
    assert_eq!(first_marked, lit_alone);
    let found = first.mark_box(0).unwrap();
    assert_eq!((found.left, found.right), (0.0, 3.0));
    assert!(first.mark_box(0).is_some());
    let none = Picture::new(
        &mut layouter,
        &store,
        term,
        &[paint(Occurrences::At(5))],
        PixelLimit::DEFAULT,
    )
    .unwrap();
    assert!(none.runs().iter().all(|run| run.departure == Label::PLAIN));
    assert_eq!(none.mark_box(0), None);
}

#[test]
fn the_arrival_and_the_departure_are_labelled_apart() {
    let mut store = TermStore::new();
    let term = parse("(λx. x x) (λy. y)", &mut store).unwrap();
    let Node::App(function, argument) = store.node(term) else { panic!("an application") };
    let paints = [
        Paint {
            root: function,
            occurrences: Occurrences::Every,
            label: Label::mark(0),
            labelling: Labelling::Arrival,
        },
        Paint {
            root: argument,
            occurrences: Occurrences::Every,
            label: Label::mark(1),
            labelling: Labelling::Departure,
        },
    ];
    let mut layouter = Layouter::new(Style::Standard);
    let picture = Picture::new(&mut layouter, &store, term, &paints, PixelLimit::DEFAULT).unwrap();
    assert!(
        picture
            .runs()
            .iter()
            .any(|run| run.arrival == Label::mark(0) && run.departure == Label::PLAIN)
    );
    assert!(
        picture
            .runs()
            .iter()
            .any(|run| run.arrival == Label::PLAIN && run.departure == Label::mark(1))
    );
    assert!(
        !picture
            .runs()
            .iter()
            .any(|run| run.arrival == Label::mark(0) && run.departure == Label::mark(1))
    );
}

#[test]
fn a_picture_past_its_limit_is_refused_before_it_is_drawn() {
    let mut store = TermStore::new();
    let term = parse("λf x. f (f (f (f x)))", &mut store).unwrap();
    let mut layouter = Layouter::new(Style::Standard);
    let error = Picture::new(&mut layouter, &store, term, &[], PixelLimit::pixels(10)).unwrap_err();
    assert!(matches!(error, PictureError::TooLarge { .. }));
    assert!(error.to_string().contains("more than the 10"));
}

#[test]
fn a_part_of_a_box_is_measured_from_its_corner_and_may_reach_past_it() {
    let whole = PictureBox { left: 100.0, top: 50.0, right: 300.0, bottom: 90.0 };
    let area = PictureBox { left: 10.0, top: 30.0, right: 20.0, bottom: 60.0 };
    assert_eq!(
        whole.part(area),
        PictureBox { left: 110.0, top: 80.0, right: 120.0, bottom: 110.0 }
    );
}
