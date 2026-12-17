//! What a step does to binders, occurrences and the copies of its
//! argument.

use super::*;

#[test]
fn a_binder_is_cut_into_a_t_over_each_occurrence_whose_arms_shrink_onto_its_line() {
    let mut store = TermStore::new();
    let texts = [
        "(λx. x x) (λy. y)",
        "(λf x. f (f x)) (λf x. f x)",
        "(λm n f x. m f (n f x)) (λf x. f (f x)) (λf x. f x)",
        "λa. (λx y. y x x) (λb. a b)",
        "(λx. x) (λy. y)",
    ];
    let mut caps = 0;
    for text in texts {
        for (index, (before, after, provenance)) in steps(&mut store, text).iter().enumerate() {
            let pairs = pairs_of(before, after, provenance);
            let at = format!("{text} step {index}");
            for cap in pairs.iter().filter(|pair| matches!(pair.pairing, Pairing::Cap { .. })) {
                let Pairing::Cap { copy } = cap.pairing else { unreachable!() };
                caps += 1;
                // The occurrence the copy takes the place of, and the line
                // of the copy that lands on it.
                let stem = pairs
                    .iter()
                    .find(|pair| {
                        pair.pairing == Pairing::Occurrence
                            && provenance.departures()[pair.before.index()]
                                == Departure::Occurrence { copy }
                    })
                    .unwrap();
                let line = pairs
                    .iter()
                    .filter(|pair| pair.pairing == Pairing::Copied { copy })
                    .find(|pair| pair.after == stem.after)
                    .unwrap();
                let mut widths = Vec::new();
                for amount in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0] {
                    let (bar, down) =
                        (cap.from.mixed(cap.to, amount), stem.from.mixed(stem.to, amount));
                    let (bar, down) = (bar.rectangle(), down.rectangle());
                    // A unit high, over the whole width of its occurrence's
                    // line, whose top it holds.
                    assert!((bar.bottom - bar.top - 1.0).abs() < 1e-9, "{at} at {amount}");
                    assert!(bar.left <= down.left + 1e-9 && down.right <= bar.right + 1e-9, "{at}");
                    assert!((bar.bottom - down.top).abs() < 1e-9, "{at} at {amount}");
                    widths.push(bar.right - bar.left);
                }
                // Its arms shrink all the way onto the line, leaving the
                // unit over it as the copy's foot reaches the occurrence's
                // top.
                assert!(widths.windows(2).all(|two| two[1] <= two[0] + 1e-9), "{at}");
                assert_eq!(*widths.last().unwrap(), 1.0, "{at}");
                let Segment::Down { bottom: foot, .. } = line.to else {
                    panic!("a root runs down")
                };
                assert_eq!(cap.to.rectangle().bottom, foot, "{at}");
                // That unit is the copy's foot, which covers it.
                let (end, root) = (cap.to.rectangle(), line.to.rectangle());
                assert_eq!((end.left, end.right), (root.left, root.right), "{at}");
                assert!(root.top <= end.top, "{at}");
            }
        }
    }
    assert!(caps > 6);
}

#[test]
fn a_binder_s_pieces_turn_with_their_occurrences() {
    let mut store = TermStore::new();
    let mut colours = colours();
    colours.copies = CopyTint::Mix;
    let steps = steps(&mut store, "(λf x. f (f (f x))) (λy. y y)");
    let (before, after, provenance) = &steps[0];
    let tween = Tween::new((before, after), provenance, &resting(&colours, before), &colours);
    let timing = Timing::new(Motion::DEFAULT);
    let pairs = pairs_of(before, after, provenance);
    // Where each occurrence's line starts, under its piece of the binder.
    let tops: Vec<(f64, f64)> = pairs
        .iter()
        .filter(|pair| pair.pairing == Pairing::Occurrence)
        .map(|pair| pair.from.mixed(pair.to, 0.0).ends().0)
        .collect();
    assert_eq!(tops.len(), 3);
    // Where each piece of the binder starts.
    let caps: Vec<Segment> = pairs
        .iter()
        .filter(|pair| matches!(pair.pairing, Pairing::Cap { .. }))
        .map(|pair| pair.from)
        .collect();
    for sample in 1..32 {
        let within = f64::from(sample) / 32.0;
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        let progress = timing.progress(within);
        let occurrences: Vec<&Ink> = inks
            .iter()
            .filter(|ink| ink.from.is_down() && tops.contains(&ink.from.ends().0))
            .collect();
        if progress >= 1.0 {
            continue;
        }
        let pieces: Vec<&Ink> = inks.iter().filter(|ink| caps.contains(&ink.from)).collect();
        assert_eq!((occurrences.len(), pieces.len()), (3, 3), "at {within}");
        // Every piece is in the colour of the occurrence it is over, as it
        // lights up, as it turns and as it goes.
        for piece in pieces {
            let Segment::Across { left, right, .. } = piece.segment() else { unreachable!() };
            let under = occurrences
                .iter()
                .find(|ink| {
                    let Segment::Down { column, .. } = ink.segment() else { unreachable!() };
                    left <= column && column <= right
                })
                .unwrap();
            assert_eq!(piece.colour, under.colour, "at {within}");
        }
    }
}

/// The bottom of the lowest line across that the subterm at `root` of
/// `tree` draws, if it draws one.
fn lowest_across(tree: &Tree, root: Position) -> Option<f64> {
    let end = tree.place(root).end;
    let strokes = tree.place(root).strokes.start..tree.place(Position(end.0 - 1)).strokes.end;
    tree.strokes()[strokes]
        .iter()
        .filter(|stroke| matches!(stroke.role, Role::AbstractionLine | Role::ApplicationLink))
        .map(|stroke| stroke.rectangle.bottom)
        .reduce(f64::max)
}

#[test]
fn an_argument_s_root_only_shrinks_to_a_unit_and_every_occurrence_ends_on_the_line_it_meets() {
    let mut store = TermStore::new();
    let texts = [
        "(λx. x x) (λy. y)",
        "λz. (λx. x x) (λy. z y)",
        "(λf x. f (f x)) (λf x. f x)",
        "λa. (λx y. y x x) (λb. a b)",
        "(λm n f x. m f (n f x)) (λf x. f (f x)) (λf x. f x)",
        "λa. (λx. x x) a",
    ];
    let amounts = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0];
    let (mut roots, mut met) = (0, 0);
    for text in texts {
        for (index, (before, after, provenance)) in steps(&mut store, text).iter().enumerate() {
            let (from, to) = (node_segments(before), node_segments(after));
            let pairs = pairs((before, &from), (after, &to), provenance);
            let at = |pair: &Pair| format!("{text} step {index}: {pair:?}");
            let lengths = |pair: &Pair| -> Vec<f64> {
                amounts.iter().map(|&amount| pair.from.mixed(pair.to, amount).length()).collect()
            };
            // Every occurrence that meets a line across ends on its top
            // edge in every frame, wherever that line goes, and never
            // reaches into it.
            for pair in pairs.iter().filter(|pair| pair.pairing == Pairing::Occurrence) {
                assert!(lengths(pair).iter().all(|&length| length >= 0.0), "{}", at(pair));
                let Segment::Down { column, bottom, .. } = pair.from else {
                    panic!("{}", at(pair))
                };
                let Some(line) = pairs.iter().find(|other| {
                    other.pairing == Pairing::Same
                        && matches!(other.from, Segment::Across { row, left, right }
                            if row - 0.5 == bottom && left <= column && column <= right)
                }) else {
                    continue;
                };
                met += 1;
                for &amount in &amounts {
                    let Segment::Down { bottom, .. } = pair.from.mixed(pair.to, amount) else {
                        unreachable!()
                    };
                    let Segment::Across { row, .. } = line.from.mixed(line.to, amount) else {
                        unreachable!()
                    };
                    assert!((bottom - (row - 0.5)).abs() < 1e-9, "{} at {amount}", at(pair));
                }
            }
            if provenance.copies() == 0 {
                continue;
            }
            // The argument's root is one line a copy, which only shrinks,
            // to a unit below the copy's lowest line across, or, for a copy
            // that is a bare variable, goes as far down as the occurrence
            // it replaces is red.
            let root = leftmost_variable(before, provenance.argument());
            let carried: Vec<&Pair> = pairs.iter().filter(|pair| pair.before == root).collect();
            assert_eq!(carried.len(), provenance.copies() as usize, "{text} step {index}");
            for pair in carried {
                let Pairing::Copied { copy } = pair.pairing else { panic!("{}", at(pair)) };
                let copy_root = provenance
                    .origins()
                    .iter()
                    .position(|origin| {
                        origin.arrival == Arrival::Copy { copy }
                            && origin.position == provenance.argument()
                    })
                    .map(|at| Position(at as u32))
                    .unwrap();
                let ((_, top), (_, bottom)) = pair.to.ends();
                let line = to[pair.after.unwrap().index()].ends().1.1;
                match lowest_across(after, copy_root) {
                    Some(lowest) => {
                        let lengths = lengths(pair);
                        let shrinks = lengths.windows(2).all(|two| two[1] <= two[0] + 1e-9);
                        assert!(shrinks, "{}", at(pair));
                        assert_eq!(bottom, (lowest + 1.0).min(line - 1.0), "{}", at(pair));
                    }
                    None => {
                        let red = pairs
                            .iter()
                            .find(|other| {
                                other.pairing == Pairing::Occurrence && other.after == pair.after
                            })
                            .unwrap_or_else(|| panic!("{}", at(pair)));
                        let ((_, red_top), (_, red_bottom)) = red.to.ends();
                        assert!(bottom >= top && bottom <= line, "{}", at(pair));
                        assert_eq!((red_top, red_bottom), (bottom, bottom), "{}", at(pair));
                        if let Some(link) = first_link_across(after, to[copy_root.index()]) {
                            assert_eq!(bottom, link, "{}", at(pair));
                        }
                    }
                }
                roots += 1;
            }
        }
    }
    assert!(roots > 0);
    assert!(met > 6, "{met}");
}

#[test]
fn an_occurrence_keeps_its_column_while_its_top_comes_down() {
    let mut store = TermStore::new();
    let steps = steps(&mut store, "(λx. x x) (λy. y)");
    let (before, after, provenance) = &steps[0];
    let colours = colours();
    let arrived = resting(&colours, before);
    let tween = Tween::new((before, after), provenance, &arrived, &colours);
    let timing = Timing::new(Motion::DEFAULT);
    // The second `x`, in column 5, from the row below `λx` to a unit above
    // the body's link, which the step leaves where it is.
    let mut tops = Vec::new();
    for within in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, timing.end] {
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        let progress = timing.progress(within);
        let lines: Vec<(f64, f64)> = inks
            .iter()
            .filter_map(|ink| match ink.segment() {
                Segment::Down { column: 5.5, top, bottom } => Some((top, bottom)),
                _ => None,
            })
            .collect();
        // It comes down to a unit above its foot only as the step ends.
        let top = lines
            .iter()
            .map(|&(top, _)| top)
            .find(|&top| (top - (1.0 + progress)).abs() < 1e-9)
            .unwrap_or_else(|| panic!("the occurrence at {within}: {lines:?}"));
        tops.push(top);
    }
    assert_eq!((tops[0], *tops.last().unwrap()), (1.0, 2.0));
    assert!(tops.windows(2).all(|pair| pair[0] <= pair[1]), "{tops:?}");
}

#[test]
fn an_occurrence_is_red_down_to_the_line_across_it_meets_past_what_lengthens_it() {
    let mut store = TermStore::new();
    // `not true`: the variable `p` is a unit long on its own, the falsity
    // it is applied to three rows high, so that the application lengthens
    // its line by two rows before it meets that application's link.
    let steps = steps(&mut store, "(λp. p (λx y. y) (λx y. x)) (λx y. x)");
    let (before, after, provenance) = &steps[0];
    let (from, to) = (node_segments(before), node_segments(after));
    let pairs = pairs((before, &from), (after, &to), provenance);
    let occurrence = pairs.iter().find(|pair| pair.pairing == Pairing::Occurrence).unwrap();
    let own = before
        .strokes_of(occurrence.before)
        .iter()
        .find(|stroke| stroke.role == Role::VariableStem)
        .unwrap()
        .rectangle;
    let link = first_link_across(before, from[occurrence.before.index()]).unwrap();
    assert!(link > own.bottom, "the application lengthens the line: {link} {own:?}");
    assert_eq!(occurrence.from.ends().1.1, link);
    // In the colours of a step, it is lit in the variable's colour down to
    // there, and white below.
    let colours = colours();
    let red = colours.redex.unwrap();
    let tween = Tween::new((before, after), provenance, &resting(&colours, before), &colours);
    let timing = Timing::new(Motion::DEFAULT);
    let mut inks = Vec::new();
    tween.inks(timing.start, &timing, &mut inks);
    let column = occurrence.from.ends().0.0;
    let lit_down_to = inks
        .iter()
        .filter(|ink| ink.colour == red && ink.from.is_down())
        .filter(|ink| ink.from.ends().0.0 == column)
        .map(|ink| ink.from.ends().1.1)
        .reduce(f64::max);
    assert_eq!(lit_down_to, Some(link));
}

#[test]
fn an_erasing_step_fades_only_the_argument_it_drops() {
    let mut store = TermStore::new();
    // `λa b. K a b` steps to `λa b. (λy. a) b`, and then drops `b`.
    let steps = steps(&mut store, "λa b. (λx y. x) a b");
    assert_eq!(steps.len(), 2);
    let (before, after, provenance) = &steps[1];
    assert_eq!(provenance.copies(), 0);
    let pairs = pairs_of(before, after, provenance);
    let count = |pairing| pairs.iter().filter(|pair| pair.pairing == pairing).count();
    assert_eq!(count(Pairing::FadesOut), 1);
    // The redex's binder, and its link.
    assert_eq!(count(Pairing::Shrinks), 1);
    assert_eq!(count(Pairing::Link), 1);
    assert_eq!(count(Pairing::Occurrence), 0);
    assert!(pairs.iter().all(|pair| !matches!(pair.pairing, Pairing::Copied { .. })));
    let fading = pairs.iter().find(|pair| pair.pairing == Pairing::FadesOut).unwrap();
    assert_eq!(before.place(fading.before).shape, Shape::Var(0));
    assert_eq!(provenance.departures()[fading.before.index()], Departure::Argument);
    // The variable `a` the body is stays where it is drawn, but for its
    // foot, which the applications below it no longer lengthen.
    assert_eq!(count(Pairing::Same), after.places().len());
}

#[test]
fn copies_of_a_bare_variable_keep_the_lengths_of_their_occurrences_as_they_move() {
    let mut checked = 0;
    for (name, motion, steps) in card_steps() {
        let timing = Timing::new(motion);
        for (index, (before, after, provenance)) in steps.iter().enumerate() {
            if !bare(before, provenance) || provenance.copies() < 2 {
                continue;
            }
            let pairs = pairs_of(before, after, provenance);
            let root = leftmost_variable(before, provenance.argument());
            // Each copy's line, and the red of the occurrence it replaces,
            // as the occurrences stand: the further right, the shorter.
            let mut copies: Vec<(Pair, Pair)> = pairs
                .iter()
                .filter(|pair| pair.before == root)
                .map(|pair| {
                    let red = pairs
                        .iter()
                        .find(|other| {
                            other.pairing == Pairing::Occurrence && other.after == pair.after
                        })
                        .unwrap();
                    (*pair, *red)
                })
                .collect();
            copies.sort_by(|one, other| one.0.to.ends().0.0.total_cmp(&other.0.to.ends().0.0));
            let named = format!("{name} step {index}");
            for progress in PROGRESSES {
                let eased = timing.progress(within_at(&timing, progress));
                let lengths: Vec<f64> = copies
                    .iter()
                    .map(|(copy, _)| copy.from.mixed(copy.to, eased).length())
                    .collect();
                let reds: Vec<f64> = copies.iter().map(|(_, red)| red.from.length()).collect();
                if progress == 0.0 {
                    // Every copy starts on the argument alike.
                    assert!(lengths.windows(2).all(|two| two[0] == two[1]), "{named}: {lengths:?}");
                    continue;
                }
                // The lengths of the copies go the way those of the
                // occurrences do, from right to left.
                for (two, red) in lengths.windows(2).zip(reds.windows(2)) {
                    if red[0] != red[1] {
                        let (copy_order, red_order) =
                            (two[0].total_cmp(&two[1]), red[0].total_cmp(&red[1]));
                        assert_eq!(
                            copy_order, red_order,
                            "{named} at {progress}: {lengths:?} {reds:?}"
                        );
                    }
                }
            }
            // The red of each occurrence shrinks to nothing at the foot of
            // its copy, under it.
            for (copy, red) in &copies {
                assert_eq!(red.to.length(), 0.0, "{named}");
                assert_eq!(red.to.ends().0, copy.to.ends().1, "{named}");
            }
            checked += 1;
        }
    }
    assert!(checked > 0);
}

#[test]
fn the_copies_of_three_plus_five_s_fifth_step_grow_longer_from_right_to_left() {
    let cards = card_steps();
    let (_, motion, steps) = cards.iter().find(|(name, ..)| name == "cards/church-add").unwrap();
    let timing = Timing::new(*motion);
    let (before, after, provenance) = &steps[4];
    assert!(bare(before, provenance));
    assert_eq!(provenance.copies(), 5);
    let pairs = pairs_of(before, after, provenance);
    let root = leftmost_variable(before, provenance.argument());
    let mut copies: Vec<&Pair> = pairs.iter().filter(|pair| pair.before == root).collect();
    copies.sort_by(|one, other| one.to.ends().0.0.total_cmp(&other.to.ends().0.0));
    for progress in &PROGRESSES[1..] {
        let eased = timing.progress(within_at(&timing, *progress));
        let lengths: Vec<f64> =
            copies.iter().map(|copy| copy.from.mixed(copy.to, eased).length()).collect();
        assert!(lengths.windows(2).all(|two| two[0] > two[1]), "at {progress}: {lengths:?}");
    }
}
