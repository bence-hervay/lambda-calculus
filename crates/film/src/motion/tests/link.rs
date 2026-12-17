//! The redex's link as a step goes.

use super::*;

/// Checks the redex's link of the step from `before` to `after` that
/// `provenance` describes, named `named`, at every part of [`PROGRESSES`]
/// of a morph timed by `timing`: drawn from the right edge of the line its
/// function hangs from to its own right end, it fades as the step goes;
/// with copies, its left end stays as far right of that line, its right
/// end as far right of the foot of the first copy and its row as far
/// under it as they start, its row on that line, which reaches it; with
/// none, it keeps its length, sliding with the argument.
fn link_follows(named: &str, (before, after): (&Tree, &Tree), provenance: &Provenance) {
    let timing = Timing::new(Motion::DEFAULT);
    let pairs = pairs_of(before, after, provenance);
    let from = node_segments(before);
    let redex = provenance.redex();
    let links: Vec<&Pair> = pairs.iter().filter(|pair| pair.pairing == Pairing::Link).collect();
    assert_eq!(links.len(), 1, "{named}");
    let link = links[0];
    assert_eq!(link.before, redex, "{named}");
    let hung = leftmost_variable(before, Position(redex.0 + 1));
    let Segment::Down { column, .. } = from[hung.index()] else { panic!("a line runs down") };
    let ((drawn, row), (right, _)) = link.from.ends();
    let (_, (whole, _)) = from[redex.index()].ends();
    assert_eq!(right, whole, "{named}");
    assert!(drawn >= column + 0.5 && drawn < right, "{named}");
    // The line the function hangs from, in its pieces, and the first
    // copy's root.
    let bar: Vec<&Pair> = pairs
        .iter()
        .filter(|pair| pair.before == hung)
        .filter(|pair| {
            matches!(pair.pairing, Pairing::Same | Pairing::Occurrence | Pairing::Extension)
        })
        .collect();
    let root = leftmost_variable(before, provenance.argument());
    let copy = pairs
        .iter()
        .find(|pair| pair.before == root && pair.pairing == Pairing::Copied { copy: 0 });
    let colours = colours();
    let tween = Tween::new((before, after), provenance, &resting(&colours, before), &colours);
    for progress in PROGRESSES {
        let within = within_at(&timing, progress);
        let eased = timing.progress(within);
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        let at = format!("{named} at {progress}");
        let Some(ink) = inks.iter().find(|ink| ink.from == link.from && ink.to == link.to) else {
            assert!(eased >= 1.0, "{at}");
            continue;
        };
        assert!((f64::from(ink.opacity) - (1.0 - eased)).abs() < 1e-6, "{at}");
        let ((left, now), (right_now, _)) = ink.segment().ends();
        assert!(left <= right_now, "{at}");
        let Some(copy) = copy else {
            assert!((right_now - left - (right - drawn)).abs() < 1e-9, "{at}");
            continue;
        };
        let Segment::Down { column: line, top, bottom } = bar[0].from.mixed(bar[0].to, eased)
        else {
            panic!("a line runs down")
        };
        let (top, bottom) = bar.iter().fold((top, bottom), |(top, bottom), pair| {
            let ((_, upper), (_, lower)) = pair.from.mixed(pair.to, eased).ends();
            (top.min(upper), bottom.max(lower))
        });
        let ((foot, _), (_, foot_row)) = copy.from.mixed(copy.to, eased).ends();
        let ((started, _), (_, started_row)) = copy.from.ends();
        assert!((left - line - (drawn - column)).abs() < 1e-9, "{at}: {left} beside {line}");
        assert!((right_now - foot - (right - started)).abs() < 1e-9, "{at}: {right_now} {foot}");
        assert!((now - foot_row - (row - started_row)).abs() < 1e-9, "{at}: {now} {foot_row}");
        assert!(top <= now && now <= bottom, "{at}: {now} off {top}..{bottom}");
    }
}

#[test]
fn a_redex_s_link_stays_on_the_line_it_hangs_on_and_on_the_first_copy_s_foot_as_it_fades() {
    let mut store = TermStore::new();
    let texts = [
        "λz. (λx. x x) (λy. z y)",
        "λz. z ((λx. x x) (λy. y))",
        "(λf x. f (f x)) (λf x. f x)",
        "λa. (λx y. y x x) (λb. a b)",
        "(λm n f x. m f (n f x)) (λf x. f (f x)) (λf x. f x)",
        "(λx y. y) (λa. a)",
        "λf. (λx. f x) f",
        "λf g. (λx. f (g x)) (λy. y)",
    ];
    let mut checked = 0;
    for text in texts {
        for (index, (before, after, provenance)) in steps(&mut store, text).iter().enumerate() {
            link_follows(&format!("{text} {index}"), (before, after), provenance);
            checked += 1;
        }
    }
    assert!(checked > 10);
}

#[test]
fn every_card_step_s_link_stays_on_the_lines_it_joins_as_it_fades() {
    let mut checked = 0;
    for (name, _, steps) in card_steps() {
        for (index, (before, after, provenance)) in steps.iter().enumerate() {
            link_follows(&format!("{name} step {index}"), (before, after), provenance);
            checked += 1;
        }
    }
    assert!(checked > 300);
}

#[test]
fn an_argument_no_copy_is_made_of_slides_right_by_its_width_as_it_fades_and_the_link_with_it() {
    let mut store = TermStore::new();
    let mut checked = 0;
    for text in ["(λx y. y) (λa. a)", "(λx. λy. y) (λa b. b a)", "λz. (λx. z) (λa. a a)"] {
        for (before, after, provenance) in steps(&mut store, text) {
            if provenance.copies() > 0 {
                continue;
            }
            let pairs = pairs_of(&before, &after, &provenance);
            let argument = provenance.argument();
            let end = before.place(argument).end;
            let from = node_segments(&before);
            let by = dropped_width(&before, &provenance);
            let dropped: Vec<&Pair> =
                pairs.iter().filter(|pair| pair.pairing == Pairing::FadesOut).collect();
            // Every line of the argument, each by the argument's width.
            assert_eq!(dropped.len(), end.index() - argument.index(), "{text}");
            for pair in dropped {
                let slid = from[pair.before.index()].moved_right(by);
                assert_eq!((pair.from, pair.to), (from[pair.before.index()], slid), "{text}");
            }
            let link = pairs.iter().find(|pair| pair.pairing == Pairing::Link).unwrap();
            assert_eq!(link.to, link.from.moved_right(by), "{text}");
            checked += 1;
        }
    }
    assert_eq!(checked, 3);
}
