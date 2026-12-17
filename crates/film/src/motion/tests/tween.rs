//! A step in motion: where it starts and ends, how it is timed, and every
//! segment of both diagrams accounted for.

use super::*;

#[test]
fn the_draw_order_is_constant_on_every_frame_in_which_a_line_is_lit() {
    let mut store = TermStore::new();
    let timing = Timing::new(Motion::DEFAULT);
    assert!(timing.start > 0.0 && timing.end < 1.0);
    let texts = [
        "λz. (λx. x x) (λy. z y)",
        "(λf x. f (f (f x))) (λy. y y)",
        "(λf x. f (f x)) (λf x. f x)",
        "λa. (λx y. y x x) (λb. a b)",
        "(λm n f x. m f (n f x)) (λf x. f (f x)) (λf x. f x)",
    ];
    let colours = colours();
    let mut compared = 0;
    for text in texts {
        // Frames through every step, one after another, each with the
        // step it is of.
        let tweens = tweens(&mut store, text, &colours);
        let frames: Vec<(usize, Vec<Ink>)> = tweens
            .iter()
            .enumerate()
            .flat_map(|(index, tween)| {
                (0..=40).map(move |part| {
                    let mut inks = Vec::new();
                    tween.inks(f64::from(part) / 40.0, &timing, &mut inks);
                    (index, inks)
                })
            })
            .collect();
        let lit = |inks: &[Ink]| inks.iter().any(|ink| ink.colour != colours.plain);
        assert!(frames.iter().any(|(_, inks)| lit(inks)), "{text}");
        for pair in frames.windows(2) {
            let ((step, first), (next, second)) = (&pair[0], &pair[1]);
            if !lit(first) && !lit(second) {
                continue;
            }
            // A frame with a line lit is drawn in the order of the frames
            // either side of it: one step's, lines known by their way.
            assert_eq!(step, next, "{text}: a step's order changes while it is lit");
            let order = |inks: &[Ink]| -> HashMap<String, usize> {
                inks.iter()
                    .enumerate()
                    .map(|(at, ink)| (format!("{:?}", (ink.from, ink.to)), at))
                    .collect()
            };
            let (before, after) = (order(first), order(second));
            for (one, &at) in &before {
                for (other, &other_at) in &before {
                    if let (Some(&now), Some(&other_now)) = (after.get(one), after.get(other)) {
                        assert_eq!(at < other_at, now < other_now, "{text} step {step}");
                        compared += 1;
                    }
                }
            }
        }
    }
    assert!(compared > 1000, "{compared}");
}

#[test]
fn a_step_starts_as_the_diagram_before_and_ends_as_the_diagram_after() {
    let mut store = TermStore::new();
    let timing = Timing::new(Motion::DEFAULT);
    let texts = [
        "(λx. x x) (λy. y)",
        "λz. (λx. x x) (λy. z y)",
        "(λx. λy. y) (λw. w w)",
        "(λf x. f (f x)) (λf x. f x)",
        "λa. (λx y. y x x) (λb. a b)",
    ];
    for text in texts {
        let mut terms = vec![parse(text, &mut store).unwrap()];
        let mut steps = Vec::new();
        let mut stepper = Stepper::new(Strategy::NormalOrder);
        while let Some(step) = stepper.step(&mut store, *terms.last().unwrap()).unwrap() {
            terms.push(step.term);
            steps.push(step);
        }
        let trees: Vec<Tree> = terms.iter().map(|&term| tree(&store, term)).collect();
        let provenances: Vec<Provenance> = steps
            .iter()
            .enumerate()
            .map(|(index, step)| {
                Provenance::new(&trees[index], &trees[index + 1], step.redex, step.contractum)
                    .unwrap()
            })
            .collect();
        let colours = colours();
        let mut ending = None;
        for (index, provenance) in provenances.iter().enumerate() {
            let (before, after) = (&trees[index], &trees[index + 1]);
            let tween =
                Tween::new((before, after), provenance, &resting(&colours, before), &colours);
            let lines =
                |tree: &Tree| sorted(node_segments(tree).iter().map(|segment| segment.rectangle()));
            // The argument's root leaves the row of the redex's link to the
            // link, which covers it.
            let mut starting = node_segments(before);
            let root = leftmost_variable(before, provenance.argument());
            if let (Segment::Across { row, .. }, Segment::Down { column, top, .. }) =
                (starting[provenance.redex().index()], starting[root.index()])
                && provenance.copies() > 0
            {
                starting[root.index()] = Segment::Down { column, top, bottom: row - 0.5 };
            }
            // The redex's link leaves the unit of the line it hangs on to
            // that line, which is drawn over it at rest.
            starting[provenance.redex().index()] = beside_its_line(before, provenance);
            let starting = sorted(starting.iter().map(|segment| segment.rectangle()));
            assert_eq!(drawn(&tween, 0.0, &timing), starting, "{text} before");
            assert_eq!(drawn(&tween, 1.0, &timing), lines(after), "{text} after");
            for (within, tree, term) in
                [(0.0, before, terms[index]), (1.0, after, terms[index + 1])]
            {
                let mut inks = Vec::new();
                tween.inks(within, &timing, &mut inks);
                let expected = draw(&store, term).unwrap().to_string();
                assert_eq!(printed(&inks, tree.whole()), expected, "{text} at {within}");
            }
            let bounds = tween.bounds();
            assert!(bounds.right >= before.whole().right && bounds.right >= after.whole().right);
            // Each step starts in the colours the step before ended in, at
            // rest, pixel by pixel.
            let ending_now = painted(&tween, 1.0, &timing, after.whole());
            if let Some(ending) = ending.replace(ending_now) {
                let starting = painted(&tween, 0.0, &timing, before.whole());
                assert_eq!(starting, ending, "{text} colours at {index}");
            }
        }
    }
}

#[test]
fn a_step_lights_up_before_it_moves_and_goes_back_to_rest_after_it() {
    let mut store = TermStore::new();
    let term = parse("(λx. x x) (λy. y)", &mut store).unwrap();
    let step = step(&mut store, term);
    let (before, after) = (tree(&store, term), tree(&store, step.term));
    let provenance = Provenance::new(&before, &after, step.redex, step.contractum).unwrap();
    let colours = colours();
    let arrived = resting(&colours, &before);
    let tween = Tween::new((&before, &after), &provenance, &arrived, &colours);
    let (redex, argument) = (colours.redex.unwrap(), colours.argument.unwrap());
    let contractum = colours.contractum.unwrap();
    let timing = Timing::new(Motion::DEFAULT);
    let worn = |within: f64| {
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        inks
    };
    // At rest as the step starts, and as it ends.
    for within in [0.0, 1.0] {
        assert!(worn(within).iter().all(|ink| ink.colour == colours.plain), "{within}");
    }
    // The parts light up while nothing moves, half way at half the time.
    let half = colours.plain.blended(redex, Motion::DEFAULT.easing.apply(0.5) as f32);
    assert!(worn(timing.start / 2.0).iter().any(|ink| ink.colour == half));
    assert_eq!(drawn(&tween, timing.start / 2.0, &timing), drawn(&tween, 0.0, &timing));
    // Lit as the morph starts: the occurrences and the binder in the
    // redex's colour, the argument in its own, the body in the
    // contractum's, the link plain.
    let inks = worn(timing.start);
    assert!(inks.iter().any(|ink| ink.colour == redex));
    assert!(inks.iter().any(|ink| ink.colour == argument));
    let lit = [redex, argument, contractum, colours.plain];
    assert!(inks.iter().all(|ink| lit.contains(&ink.colour)));
    // Only the link, plain, fades while the lines move, as far as they
    // have moved.
    let middle = (timing.start + timing.end) / 2.0;
    let inks = worn(middle);
    let fading: Vec<&Ink> = inks.iter().filter(|ink| ink.opacity < 1.0).collect();
    assert_eq!(fading.len(), 1);
    assert!(!fading[0].segment().is_down() && fading[0].colour == colours.plain);
    let faded = 1.0 - timing.progress(middle);
    assert!((f64::from(fading[0].opacity) - faded).abs() < 1e-6);
    // Landed, `(λy. y) (λy. y)`: the application is the body's and the
    // rest is the copies', but for what the application lengthens the
    // copies' lines by, from its top edge down, which is no variable's.
    // The redex's link has gone: nothing is left faded, and so nothing
    // of it inside the body's link it went into.
    let inks = worn(timing.end);
    assert!(inks.iter().all(|ink| ink.opacity >= 1.0));
    let links =
        inks.iter().filter(|ink| matches!(ink.segment(), Segment::Across { row, .. } if row > 0.5));
    assert!(links.into_iter().all(|ink| ink.colour == contractum));
    let plain: Vec<Segment> = inks
        .iter()
        .filter(|ink| ink.colour == colours.plain && ink.segment().length() > 0.0)
        .map(Ink::segment)
        .collect();
    assert!(
        plain.iter().all(
            |segment| matches!(segment, Segment::Down { column, top, .. } if [1.5, 5.5].contains(column) && *top >= 2.0)
        ),
        "{plain:?}"
    );
    assert!(inks.iter().all(|ink| [contractum, argument, colours.plain].contains(&ink.colour)));
    // They go back to rest while nothing moves or fades.
    let resting = (timing.end + 1.0) / 2.0;
    assert!(worn(resting).iter().all(|ink| ink.opacity == 1.0));
    assert_eq!(drawn(&tween, resting, &timing), drawn(&tween, 1.0, &timing));
    assert!(worn(resting).iter().any(|ink| ink.colour != colours.plain));
    // A step with no hold lights nothing up.
    let unlit = Timing::new(Motion { hold: 0.0, ..Motion::DEFAULT });
    let mut inks = Vec::new();
    tween.inks(0.5, &unlit, &mut inks);
    assert!(inks.iter().all(|ink| ink.colour == colours.plain));
}

#[test]
fn copies_can_land_as_a_mix_of_the_argument_and_the_variable() {
    let mut store = TermStore::new();
    let term = parse("(λx. x x) (λy. y)", &mut store).unwrap();
    let step = step(&mut store, term);
    let (before, after) = (tree(&store, term), tree(&store, step.term));
    let provenance = Provenance::new(&before, &after, step.redex, step.contractum).unwrap();
    let colours = StepColours { copies: CopyTint::Mix, ..colours() };
    let arrived = resting(&colours, &before);
    let tween = Tween::new((&before, &after), &provenance, &arrived, &colours);
    let timing = Timing::new(Motion::DEFAULT);
    let mixed = colours.argument.unwrap().blended(colours.redex.unwrap(), 0.5);
    let mut inks = Vec::new();
    tween.inks(timing.end, &timing, &mut inks);
    let contractum = colours.contractum.unwrap();
    let landed = [contractum, mixed, colours.plain];
    assert!(inks.iter().all(|ink| landed.contains(&ink.colour)));
    assert!(inks.iter().filter(|ink| ink.colour == mixed).count() >= 4);
    // And they go back to rest.
    inks.clear();
    tween.inks(1.0, &timing, &mut inks);
    assert!(inks.iter().all(|ink| ink.colour == colours.plain));
}

#[test]
fn copies_fan_out_from_the_argument_as_everything_else_moves() {
    let mut store = TermStore::new();
    let term = parse("λz. (λx. x (z x)) (λy. y)", &mut store).unwrap();
    let step = step(&mut store, term);
    let (before, after) = (tree(&store, term), tree(&store, step.term));
    let provenance = Provenance::new(&before, &after, step.redex, step.contractum).unwrap();
    assert_eq!(provenance.copies(), 2);
    let colours = colours();
    let arrived = resting(&colours, &before);
    let tween = Tween::new((&before, &after), &provenance, &arrived, &colours);
    let timing = Timing::new(Motion::DEFAULT);
    let pairs = pairs_of(&before, &after, &provenance);
    for within in [timing.start + 0.01, timing.landing() / 2.0, 0.9] {
        let progress = timing.progress(within);
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        // Every segment of every copy is on its way from the argument's
        // segment, every edge as far along as the morph, and whole.
        let mut seen = [0; 2];
        for pair in &pairs {
            let Pairing::Copied { copy } = pair.pairing else { continue };
            let way = pair.from.mixed(pair.to, progress);
            let ink = inks
                .iter()
                .find(|ink| ink.segment().travel(way).1 < 1e-9)
                .unwrap_or_else(|| panic!("copy {copy} at {within}"));
            assert_eq!(ink.opacity, 1.0);
            seen[copy as usize] += 1;
        }
        assert_eq!(seen, [2, 2]);
    }
}

#[test]
fn every_segment_of_both_diagrams_is_accounted_for_exactly_once() {
    let mut store = TermStore::new();
    let texts = [
        "(λx. x x) (λy. y)",
        "λz. (λx. x x) (λy. z y)",
        "(λx. λy. y) (λw. w w)",
        "(λf x. f (f x)) (λf x. f x)",
        "λa. (λx y. y x x) (λb. a b)",
        "(λm n f x. m f (n f x)) (λf x. f (f x)) (λf x. f x)",
        "λa b. (λx y. x) a b",
        "(λp. p (λx y. y) (λx y. x)) (λx y. x)",
        "λa. (λx. a (λb c d. d) x) (λe. e)",
    ];
    for text in texts {
        for (index, (before, after, provenance)) in steps(&mut store, text).iter().enumerate() {
            let (from, to) = (node_segments(before), node_segments(after));
            let pairs = pairs((before, &from), (after, &to), provenance);
            let at = |pair: &Pair| format!("{text} step {index}: {pair:?}");
            // The line of the copy an occurrence becomes: above its foot,
            // and below.
            let cut_below = |pair: &Pair| {
                let line = to[pair.after.unwrap().index()];
                let Segment::Down { column, top, bottom } = line else {
                    panic!("{}", at(pair));
                };
                let foot = pair.to.ends().0.1;
                (
                    Segment::Down { column, top, bottom: foot },
                    Segment::Down { column, top: foot, bottom },
                )
            };
            let mut ends = vec![0; to.len()];
            let mut starts = vec![0; from.len()];
            // The argument's root, its leftmost line, starts the copies but
            // for the row of the redex's link, which is the link's; and an
            // occurrence's line is two pieces where applications lengthen
            // it.
            let piece_of = |pair: &Pair| {
                let whole = from[pair.before.index()];
                let (Segment::Down { column, top, bottom }, Segment::Down { column: line, .. }) =
                    (pair.from, whole)
                else {
                    return false;
                };
                let (whole_top, whole_bottom) = whole.ends();
                column == line
                    && pair.from != whole
                    && (top == whole_top.1 || bottom == whole_bottom.1)
            };
            for pair in &pairs {
                if pair.pairing == Pairing::Link {
                    assert_eq!(pair.from, beside_its_line(before, provenance), "{}", at(pair));
                } else if !piece_of(pair) && !matches!(pair.pairing, Pairing::Cap { .. }) {
                    assert_eq!(pair.from, from[pair.before.index()], "{}", at(pair));
                }
                match pair.pairing {
                    Pairing::Same => {
                        let after = pair.after.unwrap();
                        assert_eq!(pair.to, to[after.index()], "{}", at(pair));
                        ends[after.index()] += 1;
                    }
                    Pairing::Copied { .. } => {
                        if piece_of(pair) {
                            let Segment::Across { row, .. } = from[provenance.redex().index()]
                            else {
                                panic!("{}", at(pair));
                            };
                            let whole = from[pair.before.index()];
                            assert_eq!(pair.from.ends().0, whole.ends().0, "{}", at(pair));
                            assert_eq!(pair.from.ends().1.1, row - 0.5, "{}", at(pair));
                        }
                        let after = pair.after.unwrap();
                        let occurrence = pairs.iter().find(|other| {
                            other.pairing == Pairing::Occurrence && other.after == Some(after)
                        });
                        let extension = pairs.iter().find(|other| {
                            other.pairing == Pairing::Extension && other.after == Some(after)
                        });
                        match occurrence {
                            // The copy's leftmost line ends where the line
                            // of the occurrence it replaced starts, which
                            // ends where its extension starts, if it has
                            // one, and they are the line after the step.
                            Some(occurrence) => {
                                let (Segment::Down { column, top, bottom }, whole) =
                                    (pair.to, to[after.index()])
                                else {
                                    panic!("{}", at(pair));
                                };
                                assert_eq!(
                                    occurrence.to,
                                    Segment::Down {
                                        column,
                                        top: bottom,
                                        bottom: occurrence.to.ends().1.1
                                    },
                                    "{}",
                                    at(pair)
                                );
                                let lowest = extension.unwrap_or(occurrence).to.ends().1.1;
                                if let Some(extension) = extension {
                                    let ((_, top), _) = extension.to.ends();
                                    assert_eq!(top, occurrence.to.ends().1.1, "{}", at(pair));
                                }
                                let joined = Segment::Down { column, top, bottom: lowest };
                                assert_eq!(joined, whole, "{}", at(pair));
                            }
                            None => assert_eq!(pair.to, to[after.index()], "{}", at(pair)),
                        }
                        ends[after.index()] += 1;
                        starts[pair.before.index()] += 1;
                    }
                    // It ends on the top edge of the line across it meets,
                    // before the step and after it, if it meets one.
                    Pairing::Occurrence => {
                        assert!(pair.after.is_some());
                        let whole = from[pair.before.index()];
                        if let Some(link) = first_link_across(before, whole) {
                            assert_eq!(pair.from.ends().1.1, link, "{}", at(pair));
                        }
                        let (_, lower) = cut_below(pair);
                        if let Some(link) = first_link_across(after, lower) {
                            assert_eq!(pair.to.ends().1.1, link.max(lower.ends().0.1));
                        }
                    }
                    // The variable's line above and the extension below
                    // are its whole line.
                    Pairing::Extension => {
                        let own = pairs
                            .iter()
                            .find(|other| {
                                other.pairing == Pairing::Occurrence && other.before == pair.before
                            })
                            .unwrap();
                        let whole = from[pair.before.index()];
                        assert_eq!(own.from.ends().0, whole.ends().0, "{}", at(pair));
                        assert_eq!(own.from.ends().1, pair.from.ends().0, "{}", at(pair));
                        assert_eq!(pair.from.ends().1, whole.ends().1, "{}", at(pair));
                    }
                    // The binder of a variable that does not occur shrinks
                    // to nothing at its start.
                    Pairing::Shrinks => {
                        let departure = provenance.departures()[pair.before.index()];
                        assert_eq!(departure, Departure::Redex, "{}", at(pair));
                        assert_ne!(pair.before, provenance.redex(), "{}", at(pair));
                        assert_eq!(provenance.copies(), 0, "{}", at(pair));
                        assert_eq!(pair.to, pair.from.shrunk_to_start(), "{}", at(pair));
                    }
                    // The link goes with the copy on the leftmost
                    // occurrence, or slides with an argument nothing is
                    // made of, keeping its length; an argument nothing is
                    // made of slides right by its width as it fades.
                    Pairing::Link => {
                        assert_eq!(pair.before, provenance.redex(), "{}", at(pair));
                        assert!(pair.from.length() > 0.0, "{}", at(pair));
                        if provenance.copies() == 0 {
                            let by = dropped_width(before, provenance);
                            assert_eq!(pair.to, pair.from.moved_right(by), "{}", at(pair));
                        }
                    }
                    Pairing::FadesOut => {
                        let argument = provenance.argument();
                        let end = before.place(argument).end;
                        assert_eq!(provenance.copies(), 0, "{}", at(pair));
                        assert!(argument <= pair.before && pair.before < end, "{}", at(pair));
                        let by = dropped_width(before, provenance);
                        assert!(by >= 1.0, "{}", at(pair));
                        assert_eq!(pair.to, pair.from.moved_right(by), "{}", at(pair));
                    }
                    // The binder's pieces are its whole line, each a unit
                    // wide in the end, a unit above the foot of its copy's
                    // line, on it.
                    Pairing::Cap { copy } => {
                        let mut caps: Vec<Segment> = pairs
                            .iter()
                            .filter(|other| matches!(other.pairing, Pairing::Cap { .. }))
                            .map(|other| other.from)
                            .collect();
                        caps.sort_by(|one, other| one.ends().0.0.total_cmp(&other.ends().0.0));
                        let whole = from[pair.before.index()];
                        assert_eq!(caps[0].ends().0, whole.ends().0, "{}", at(pair));
                        assert_eq!(caps[caps.len() - 1].ends().1, whole.ends().1, "{}", at(pair));
                        assert!(caps.windows(2).all(|two| two[0].ends().1 == two[1].ends().0));
                        let copied = pairs
                            .iter()
                            .find(|other| {
                                other.pairing == Pairing::Copied { copy } && piece_of(other)
                            })
                            .unwrap();
                        let Segment::Down { column, bottom, .. } = copied.to else {
                            panic!("{}", at(pair));
                        };
                        let (left, right) = (column - 0.5, column + 0.5);
                        let cap = Segment::Across { row: bottom - 0.5, left, right };
                        assert_eq!(pair.to, cap, "{}", at(pair));
                    }
                }
                if !matches!(
                    pair.pairing,
                    Pairing::Copied { .. } | Pairing::Extension | Pairing::Cap { copy: 1.. }
                ) {
                    starts[pair.before.index()] += 1;
                }
            }
            assert!(ends.iter().all(|&count| count == 1), "{text} step {index}: {ends:?}");
            // Every segment of the argument goes to every copy.
            for (position, &count) in starts.iter().enumerate() {
                let expected = match provenance.departures()[position] {
                    Departure::Argument => provenance.copies().max(1),
                    _ => 1,
                };
                assert_eq!(count, expected, "{text} step {index} at {position}");
            }
            // Only what nothing is made of fades.
            let fading = pairs.iter().filter(|pair| pair.pairing == Pairing::FadesOut).count();
            if provenance.copies() > 0 {
                assert_eq!(fading, 0, "{text} step {index}");
            }
        }
    }
}

#[test]
fn a_copying_step_carries_a_whole_copy_to_each_occurrence_and_leaves_its_line_in_its_column() {
    let mut store = TermStore::new();
    // `(λx. x x) (λy. y)`: the application, `λx`, the body's application,
    // its two occurrences of `x`, and the argument, `λy` and `y`; after
    // it, the body's application and the two copies, `λy` and `y` each.
    let steps = steps(&mut store, "(λx. x x) (λy. y)");
    let (before, after, provenance) = &steps[0];
    let pairs = pairs_of(before, after, provenance);
    let (from, to) = (node_segments(before), node_segments(after));
    let find = |at: u32, pairing: Pairing| {
        let found: Vec<&Pair> = pairs
            .iter()
            .filter(|pair| pair.before == Position(at) && pair.pairing == pairing)
            .filter(|pair| pair.from.is_down() == from[at as usize].is_down())
            .collect();
        assert_eq!(found.len(), 1, "{pairing:?} from {at}");
        *found[0]
    };
    let down = |column: f64, top: f64, bottom: f64| Segment::Down { column, top, bottom };
    let across = |row: f64, left: f64, right: f64| Segment::Across { row, left, right };
    // Both copies are carried alike from the argument, which is left empty.
    for (copy, (line, stem)) in [(0, (1, 2)), (1, (3, 4))] {
        assert_eq!(find(5, Pairing::Copied { copy }).after, Some(Position(line)));
        assert_eq!(find(5, Pairing::Copied { copy }).to, to[line as usize]);
        assert_eq!(find(6, Pairing::Copied { copy }).after, Some(Position(stem)));
    }
    assert!(pairs.iter().all(|pair| pair.to != from[5] && pair.to != from[6]));
    // The argument's root goes whole, from `λy` down to the redex's link,
    // whose row is the link's, and shrinks from below to a unit under
    // `λy`, its lowest line across, at every copy.
    assert_eq!(from[0], across(4.5, 1.0, 10.0));
    assert_eq!(from[6], down(9.5, 1.0, 5.0));
    for copy in [0, 1] {
        assert_eq!(find(6, Pairing::Copied { copy }).from, down(9.5, 1.0, 4.0));
    }
    assert_eq!(find(6, Pairing::Copied { copy: 0 }).to, down(1.5, 1.0, 2.0));
    assert_eq!(find(6, Pairing::Copied { copy: 1 }).to, down(5.5, 1.0, 2.0));
    assert!(pairs.iter().filter(|pair| pair.before == Position(6)).count() == 2);
    // Each occurrence stays in its column, its top coming down onto the
    // copy's foot and its bottom on the top edge of the body's link, which
    // the step leaves where it is. The first is the redex's leftmost line,
    // down past the link to the foot of the application: the variable
    // itself is its line down to the body's link, and below is the rest of
    // its line, which goes to the rest of the copy's. The copy's foot is
    // on the link, so each shrinks to nothing there.
    assert_eq!(from[3], down(1.5, 1.0, 7.0));
    let first = find(3, Pairing::Occurrence);
    assert_eq!(first.from, down(1.5, 1.0, 2.0));
    assert_eq!((first.after, first.to), (Some(Position(2)), down(1.5, 2.0, 2.0)));
    let lengthened = find(3, Pairing::Extension);
    assert_eq!((lengthened.from, lengthened.to), (down(1.5, 2.0, 7.0), down(1.5, 2.0, 5.0)));
    assert_eq!(to[2], down(1.5, 1.0, 5.0));
    let second = find(4, Pairing::Occurrence);
    assert_eq!(second.from, down(5.5, 1.0, 2.0));
    assert_eq!((second.after, second.to), (Some(Position(4)), down(5.5, 2.0, 2.0)));
    assert_eq!(find(4, Pairing::Extension).to, down(5.5, 2.0, 3.0));
    assert_eq!(from[4], down(5.5, 1.0, 3.0));
    // The body's application stays. The redex's link, drawn from the
    // right edge of the first occurrence's line, which it hangs on, so as
    // never to cover it, goes with the first copy, its right end on the
    // copy's foot and on the row under it, its left end on that line,
    // which the copy lands on: so it shrinks to nothing on the body's link.
    assert_eq!(find(2, Pairing::Same).after, Some(Position(0)));
    let Segment::Across { row: body, .. } = find(2, Pairing::Same).to else {
        panic!("a link runs across");
    };
    assert_eq!(body, 2.5);
    assert_eq!(find(0, Pairing::Link).from, across(4.5, 2.0, 10.0));
    assert_eq!(find(0, Pairing::Link).to, across(2.5, 2.0, 2.0));
    // `λx` is cut half way between the occurrences, and each piece shrinks
    // onto its copy's line, to the unit over it, a unit above the copy's
    // foot.
    assert_eq!(from[1], across(0.5, 0.0, 7.0));
    let cap = |copy| find(1, Pairing::Cap { copy });
    assert_eq!((cap(0).from, cap(0).to), (across(0.5, 0.0, 3.5), across(1.5, 1.0, 2.0)));
    assert_eq!((cap(1).from, cap(1).to), (across(0.5, 3.5, 7.0), across(1.5, 5.0, 6.0)));
    assert_eq!(pairs.len(), after.places().len() + 7);
}

#[test]
fn every_position_length_and_fade_of_a_step_goes_by_one_easing() {
    let mut store = TermStore::new();
    let colours = colours();
    let tweens = tweens(&mut store, "(λf x. f (f x)) (λf x. f x)", &colours);
    for easing in [Easing::Smooth, Easing::EaseIn, Easing::ExpoOut] {
        let timing = Timing::new(Motion { easing, ..Motion::DEFAULT });
        let (start, end) = (timing.start, timing.end);
        assert!(0.0 < start && end < 1.0);
        for tween in &tweens {
            for sample in 0..=64 {
                let within = f64::from(sample) / 64.0;
                let mut inks = Vec::new();
                tween.inks(within, &timing, &mut inks);
                // The one easing over the morph, and over the light coming
                // up before it and going after it.
                let moved = easing.apply(((within - start) / (end - start)).clamp(0.0, 1.0));
                let (rising, falling) = (
                    easing.apply((within / start).clamp(0.0, 1.0)),
                    easing.apply(((1.0 - within) / (1.0 - end)).clamp(0.0, 1.0)),
                );
                let lit = f64::from(timing.lit(within));
                let close = |one: f64, other: f64| (one - other).abs() < 1e-6;
                if within < start {
                    assert!(close(lit, rising), "{easing} lit at {within}");
                } else if within > end {
                    assert!(close(lit, falling), "{easing} lit at {within}");
                }
                for ink in &inks {
                    assert!(close(ink.progress, moved), "{easing} at {within}");
                    // Every end, and so every length and width, is where
                    // it starts and a share of the way to where it ends,
                    // the same share for all.
                    let ((from, to), now) =
                        ((ink.from.ends(), ink.to.ends()), ink.segment().ends());
                    for (start, end, now) in [(from.0, to.0, now.0), (from.1, to.1, now.1)] {
                        assert!(close(now.0, start.0 + moved * (end.0 - start.0)));
                        assert!(close(now.1, start.1 + moved * (end.1 - start.1)));
                    }
                    let (was, will) = (ink.from.length(), ink.to.length());
                    assert!(close(ink.segment().length(), was + moved * (will - was)));
                    // What fades fades as it moves.
                    let opacity = f64::from(ink.opacity);
                    assert!(opacity == 1.0 || close(opacity, 1.0 - moved), "{easing} at {within}");
                }
            }
        }
    }
}

#[test]
fn every_change_in_a_step_starts_on_one_frame_and_lands_on_one_frame() {
    let mut store = TermStore::new();
    let colours = colours();
    // A step of three seconds, sixty frames a second: a fixed time, however
    // far its lines go.
    let frames = 180u32;
    let timing = Timing::new(Motion::DEFAULT);
    let within = |frame: u32| f64::from(frame) / f64::from(frames);
    let starts = (0..=frames).find(|&frame| within(frame) > timing.start).unwrap();
    let lands = (0..=frames).find(|&frame| within(frame) >= timing.end).unwrap();
    assert!(0 < starts && starts < lands && lands < frames);
    let texts = [
        "(λf x. f (f (f x))) (λy. y y)",
        "(λm n f x. m f (n f x)) (λf x. f (f x)) (λf x. f x)",
        "(λx. λy. y) (λw. w w)",
    ];
    for text in texts {
        for (index, tween) in tweens(&mut store, text, &colours).iter().enumerate() {
            let at = |frame: u32| {
                let mut inks = Vec::new();
                tween.inks(within(frame), &timing, &mut inks);
                inks
            };
            let step = format!("{text} step {index}");
            // Nothing has moved or faded on the frame before the morph.
            for ink in at(starts - 1) {
                assert_eq!((ink.segment(), ink.opacity), (ink.from, 1.0), "{step}");
            }
            // Everything that moves has left on the first frame of it, and
            // none has arrived on its last.
            for ink in at(starts).iter().filter(|ink| ink.moving()) {
                assert_ne!(ink.segment(), ink.from, "{step}");
            }
            for ink in at(lands - 1) {
                if ink.moving() {
                    assert_ne!(ink.segment(), ink.to, "{step}");
                }
                assert!(ink.opacity > 0.0, "{step}");
            }
            // Everything is where it ends, and what fades has gone, on the
            // frame the morph ends and every frame after it.
            for frame in lands..=frames {
                for ink in at(frame) {
                    assert_eq!((ink.segment(), ink.opacity), (ink.to, 1.0), "{step} {frame}");
                }
            }
        }
    }
}

#[test]
fn no_line_turns_or_tilts_in_a_step() {
    let mut store = TermStore::new();
    let texts = [
        "(λx. x x) (λy. y)",
        "λz. (λx. x (z x)) (λy. y)",
        "(λf x. f (f (f x))) (λy. y y)",
        "(λm n f x. m f (n f x)) (λf x. f (f x)) (λf x. f x)",
        "λa b. (λx y. x) a b",
    ];
    let kind = |shape: Shape| match shape {
        Shape::Var(_) => "down",
        Shape::Abs | Shape::App { .. } => "across",
    };
    for text in texts {
        for (index, (before, after, provenance)) in steps(&mut store, text).iter().enumerate() {
            for pair in pairs_of(before, after, provenance) {
                // A line runs down or across before the step, after it,
                // and so all the way, and is a line of the same kind of
                // node at both ends.
                assert_eq!(pair.from.is_down(), pair.to.is_down(), "{text} step {index}");
                let down = kind(before.place(pair.before).shape) == "down";
                assert_eq!(pair.from.is_down(), down, "{text} step {index}");
                if let Some(position) = pair.after {
                    assert_eq!(
                        kind(before.place(pair.before).shape),
                        kind(after.place(position).shape)
                    );
                }
            }
        }
    }
}

#[test]
#[should_panic(expected = "a line keeps its direction")]
fn a_line_down_cannot_become_one_across() {
    let down = Segment::Down { column: 1.5, top: 1.0, bottom: 3.0 };
    let _ = down.mixed(Segment::Across { row: 0.5, left: 0.0, right: 3.0 }, 0.5);
}

#[test]
fn a_step_s_phases_are_parts_of_it_however_long_it_lasts() {
    let timing = Timing::new(Motion::DEFAULT);
    // Half the hold to light up before the morph and half to go back to
    // rest after it, and the step counts as the morph ends.
    assert_eq!((timing.start, timing.end), (0.125, 0.875));
    assert_eq!(timing.landing(), timing.end);
    assert_eq!(timing.progress(timing.start), 0.0);
    assert_eq!(timing.progress(timing.end), 1.0);
    // Smootherstep is half way half way through, and flat at both ends.
    assert_eq!(Motion::DEFAULT.easing, Easing::Smoother);
    assert!((timing.progress(0.5) - 0.5).abs() < 1e-12);
    let gentle = timing.start + (timing.end - timing.start) * 0.01;
    assert!(timing.progress(gentle) < 1e-5);
    // Lit from nothing to all and back to nothing.
    assert_eq!((timing.lit(0.0), timing.lit(timing.start), timing.lit(0.5)), (0.0, 1.0, 1.0));
    assert_eq!((timing.lit(timing.end), timing.lit(1.0)), (1.0, 0.0));
    assert!((timing.lit(timing.start / 2.0) - 0.5).abs() < 1e-6);
    // However long the step, the same parts of it: a quarter of a 3 s
    // step held is 0.75 s, a quarter of a 0.3 s one 0.075 s.
    for step in [3.0, 0.3] {
        let held = (timing.start + (1.0 - timing.end)) * step;
        assert!((held - step / 4.0).abs() < 1e-12, "{step}");
    }
    // With no hold the morph is the whole step and nothing lights up.
    let none = Timing::new(Motion { hold: 0.0, ..Motion::DEFAULT });
    assert_eq!((none.start, none.end, none.lit(0.5)), (0.0, 1.0, 0.0));
}
