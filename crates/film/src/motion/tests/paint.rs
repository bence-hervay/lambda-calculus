//! How a step is painted: its colours, what lies over what, and no seam
//! or fringe where lines meet.

use super::*;

#[test]
fn copies_are_drawn_over_what_the_step_works_on_over_the_rest_furthest_last_in_each() {
    let mut store = TermStore::new();
    let steps = steps(&mut store, "λz. (λx. x (z x)) (λy. y)");
    let (before, after, provenance) = &steps[0];
    let colours = colours();
    let arrived = resting(&colours, before);
    let tween = Tween::new((before, after), provenance, &arrived, &colours);
    let timing = Timing::new(Motion::DEFAULT);
    let pairs = pairs_of(before, after, provenance);
    let mut order = None;
    for within in [0.2, 0.3, 0.4, 0.5, 0.6] {
        let progress = timing.progress(within);
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        // Each ink is the pair it is on its way along.
        let drawn: Vec<usize> = inks
            .iter()
            .map(|ink| {
                pairs
                    .iter()
                    .position(|pair| {
                        pair.from.mixed(pair.to, progress).travel(ink.segment()).1 < 1e-9
                    })
                    .unwrap()
            })
            .collect();
        // The rest, then what the step works on where it stands, then the
        // copies.
        let ranks: Vec<(u8, (f64, f64))> = drawn
            .iter()
            .map(|&at| {
                let pair = &pairs[at];
                let layer = match pair.pairing {
                    Pairing::Same => 0,
                    Pairing::Occurrence
                    | Pairing::Extension
                    | Pairing::Cap { .. }
                    | Pairing::Shrinks
                    | Pairing::Link
                    | Pairing::FadesOut => 1,
                    Pairing::Copied { .. } => 2,
                };
                (layer, pair.from.travel(pair.to))
            })
            .collect();
        assert!(ranks.windows(2).all(|pair| pair[0] <= pair[1]), "furthest last at {within}");
        let layers: Vec<u8> = ranks.iter().map(|&(layer, _)| layer).collect();
        assert!([0, 1, 2].iter().all(|layer| layers.contains(layer)), "{layers:?}");
        for (ink, &at) in inks.iter().zip(&drawn) {
            assert_eq!(ink.moving(), pairs[at].from != pairs[at].to);
        }
        if let Some(order) = order.replace(drawn.clone()) {
            assert_eq!(order, drawn, "the order holds at {within}");
        }
        // The copies of the argument are drawn last.
        let last = pairs[*drawn.last().unwrap()];
        assert_eq!(provenance.departures()[last.before.index()], Departure::Argument);
        // Both copies of `λy. y`, two lines each.
        assert_eq!(layers.iter().filter(|&&layer| layer == 2).count(), 4);
    }
}

#[test]
fn a_line_laid_over_another_hides_it_where_they_cross() {
    let mapping = Mapping { left: 0.0, top: 0.0, across: 1.0, down: 1.0 };
    let (red, blue) = (Rgb::grey(1.0), Rgb::grey(0.0));
    let line = |segment, colour| Ink::resting(segment, colour, 1.0, false);
    let across = line(Segment::Across { row: 2.5, left: 0.0, right: 5.0 }, red);
    let down = line(Segment::Down { column: 2.5, top: 0.0, bottom: 5.0 }, blue);
    let mut accumulator = Accumulator::new(5, 5);
    paint(&[across, down], mapping, &mut accumulator);
    let (light, cover) = accumulator.pixel(2, 2);
    assert!((cover - 1.0).abs() < 1e-6);
    assert!(light[0].abs() < 1e-6, "the line laid last is on top");
    let mut accumulator = Accumulator::new(5, 5);
    paint(&[down, across], mapping, &mut accumulator);
    let (light, _) = accumulator.pixel(2, 2);
    assert!((light[0] - red.red).abs() < 1e-6);
}

#[test]
fn an_emphasised_line_is_laid_over_the_rest_at_least_two_frame_pixels_thick() {
    // Ten picture pixels to a frame pixel: a line one picture pixel wide
    // covers a tenth of a pixel, halves of two here.
    let mapping = Mapping { left: 0.0, top: 0.0, across: 0.1, down: 0.1 };
    let (red, blue) = (Rgb::grey(1.0), Rgb::grey(0.0));
    let down = |emphasised| {
        Ink::resting(Segment::Down { column: 10.0, top: 0.0, bottom: 50.0 }, red, 1.0, emphasised)
    };
    // On its way down, a picture pixel from where it started.
    let across = Ink {
        to: Segment::Across { row: 35.0, left: 0.0, right: 50.0 },
        progress: 0.1,
        ..Ink::resting(Segment::Across { row: 25.0, left: 0.0, right: 50.0 }, blue, 1.0, false)
    };
    for (emphasised, cover) in [(false, 0.05), (true, 1.0)] {
        let mut accumulator = Accumulator::new(5, 5);
        paint(&[down(emphasised)], mapping, &mut accumulator);
        for column in [0, 1] {
            let (_, covered) = accumulator.pixel(column, 1);
            assert!((f64::from(covered) - cover).abs() < 1e-6, "{covered} for {emphasised}");
        }
        assert_eq!(accumulator.pixel(2, 1).1, 0.0);
    }
    // Given first, it is still laid over a line that moves.
    let mut accumulator = Accumulator::new(5, 5);
    paint(&[down(true), across], mapping, &mut accumulator);
    let (light, _) = accumulator.pixel(1, 2);
    let (under, _) = accumulator.pixel(3, 2);
    assert!(light[0] > under[0] + 0.5, "the emphasised line on top: {light:?} over {under:?}");
}

#[test]
fn the_lines_of_an_emphasised_colour_are_drawn_last_wherever_they_are_carried() {
    let mut store = TermStore::new();
    let steps = steps(&mut store, "λz. (λx. x (z x)) (λy. y)");
    let (before, after, provenance) = &steps[0];
    let argument = Rgb::of_hue(Hue::new(200.0).unwrap());
    // The argument, `λy. y`, carried in its own colour.
    let mut initial = vec![Rgb::grey(0.6); before.places().len()];
    let at = provenance.argument().index();
    initial[at..before.place(provenance.argument()).end.index()].fill(argument);
    // No colours of the substitution's own over the carried ones.
    let colours = StepColours {
        carried: Some(initial.clone()),
        emphasised: vec![argument],
        redex: None,
        argument: None,
        ..colours()
    };
    let tween = Tween::new((before, after), provenance, &initial, &colours);
    let timing = Timing::new(Motion::DEFAULT);
    for within in [0.0, 0.3, timing.end] {
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        let emphasised = inks.iter().filter(|ink| ink.emphasised).count();
        assert!(emphasised > 0);
        assert!(inks.iter().all(|ink| ink.emphasised == (ink.colour == argument)));
        assert!(inks[inks.len() - emphasised..].iter().all(|ink| ink.emphasised));
    }
}

/// Whether every pixel of `accumulator` is empty or wholly covered in one
/// of `colours`: nothing mixed at an edge, a seam or a fringe.
fn in_colours_alone(accumulator: &Accumulator, colours: &[Rgb]) -> Result<(), String> {
    for row in 0..accumulator.height() {
        for column in 0..accumulator.width() {
            let (light, cover) = accumulator.pixel(column, row);
            if cover == 0.0 {
                continue;
            }
            let pure = (cover - 1.0).abs() < 1e-5
                && colours.iter().any(|colour| {
                    (light[0] - colour.red).abs() < 1e-5
                        && (light[1] - colour.green).abs() < 1e-5
                        && (light[2] - colour.blue).abs() < 1e-5
                });
            if !pure {
                return Err(format!("({column}, {row}): {light:?} at {cover}"));
            }
        }
    }
    Ok(())
}

/// Views of the picture a frame pixel or more to a picture pixel, at
/// scales and offsets that are not whole.
const NEAR: [Mapping; 4] = [
    Mapping { left: 0.0, top: 0.0, across: 1.0, down: 1.0 },
    Mapping { left: -0.3, top: 0.0, across: 2.5, down: 2.5 },
    Mapping { left: 0.37, top: -1.13, across: 3.7, down: 3.7 },
    Mapping { left: -2.0, top: -0.5, across: 7.25, down: 6.5 },
];

#[test]
fn a_step_at_rest_is_drawn_in_its_colours_alone_however_near_the_view() {
    let mut store = TermStore::new();
    let colours = colours();
    for text in ["(λx. x x) (λy. y)", "λz. (λx. x (z x)) (λy. y)", "(λf x. f (f x)) (λf x. f x)"]
    {
        let steps = steps(&mut store, text);
        let (before, after, provenance) = &steps[0];
        let arrived = resting(&colours, before);
        let tween = Tween::new((before, after), provenance, &arrived, &colours);
        let timing = Timing::new(Motion { hold: 0.0, ..Motion::DEFAULT });
        for within in [0.0, timing.end] {
            let mut inks = Vec::new();
            tween.inks(within, &timing, &mut inks);
            let used: Vec<Rgb> = inks.iter().map(|ink| ink.colour).collect();
            for mapping in NEAR {
                let mut accumulator = Accumulator::new(160, 120);
                paint(&inks, mapping, &mut accumulator);
                let drawn = in_colours_alone(&accumulator, &used);
                assert_eq!(drawn, Ok(()), "{text} at {within} through {mapping:?}");
            }
        }
    }
}

#[test]
fn lines_that_meet_leave_no_seam_even_on_their_way() {
    let colour = Rgb::grey(0.8);
    let on_the_way = |from: Segment, to: Segment| Ink {
        to,
        progress: 0.37,
        ..Ink::resting(from, colour, 1.0, false)
    };
    let down = |column, top, bottom| Segment::Down { column, top, bottom };
    let across = |row, left, right| Segment::Across { row, left, right };
    // A line down cut in two, and a line across with a line down hanging
    // from it, each moving a picture pixel and a bit.
    let pieces = [
        on_the_way(down(2.5, 1.0, 4.0), down(2.5, 2.0, 5.0)),
        on_the_way(down(2.5, 4.0, 7.0), down(2.5, 5.0, 8.0)),
        on_the_way(across(1.5, 4.0, 9.0), across(2.5, 4.0, 9.0)),
        on_the_way(down(4.5, 2.0, 6.0), down(4.5, 3.0, 7.0)),
    ];
    for mapping in NEAR {
        let mut accumulator = Accumulator::new(80, 80);
        paint(&pieces, mapping, &mut accumulator);
        // Every pixel the lines cover whole, inside where they meet, is
        // covered whole: down the middle of the first line, and along the
        // line across where the second hangs.
        let inside = |x: f64, y: f64| {
            let (column, row) =
                ((x - mapping.left) * mapping.across, (y - mapping.top) * mapping.down);
            accumulator.pixel(column as u32, row as u32).1
        };
        for y in [4.37, 5.37] {
            let cover = inside(2.5, y);
            assert!((cover - 1.0).abs() < 1e-5, "{cover} at {y} through {mapping:?}");
        }
        for (x, y) in [(4.5, 2.87), (4.5, 3.37)] {
            let cover = inside(x, y);
            assert!((cover - 1.0).abs() < 1e-5, "{cover} at ({x}, {y}) through {mapping:?}");
        }
    }
}

#[test]
fn a_line_laid_exactly_over_another_leaves_no_fringe_of_it() {
    let (under, over) = (Rgb::grey(1.0), Rgb::grey(0.0));
    let from = Segment::Down { column: 3.5, top: 1.0, bottom: 6.0 };
    let to = Segment::Down { column: 5.5, top: 2.0, bottom: 4.0 };
    for progress in [0.0, 0.29, 0.5, 1.0] {
        let line = |colour| Ink { to, progress, ..Ink::resting(from, colour, 1.0, false) };
        for mapping in NEAR {
            let mut accumulator = Accumulator::new(80, 80);
            paint(&[line(under), line(over)], mapping, &mut accumulator);
            for row in 0..80 {
                for column in 0..80 {
                    let (light, _) = accumulator.pixel(column, row);
                    assert!(light[0].abs() < 1e-6, "({column}, {row}) at {progress}: {light:?}");
                }
            }
        }
    }
}

#[test]
fn lines_that_fade_together_are_one_shape_where_one_lies_on_another() {
    let mapping = Mapping { left: 0.0, top: 0.0, across: 1.0, down: 1.0 };
    let (link, stub, under) = (Rgb::grey(1.0), Rgb::grey(0.5), Rgb::grey(0.25));
    // A link across and a stub hanging from its right end, both half
    // faded, over a line that stays whole.
    let fading = |segment, colour| Ink::resting(segment, colour, 0.5, false);
    let inks = [
        Ink::resting(Segment::Down { column: 4.5, top: 0.0, bottom: 8.0 }, under, 1.0, false),
        fading(Segment::Across { row: 5.5, left: 0.0, right: 5.0 }, link),
        fading(Segment::Down { column: 4.5, top: 2.0, bottom: 6.0 }, stub),
    ];
    let mut accumulator = Accumulator::new(8, 8);
    paint(&inks, mapping, &mut accumulator);
    let half_over = |colour: Rgb| [0.5 * colour.red + 0.5 * under.red, 0.0, 0.0];
    // Where they overlap, only the stub shows over the line under both,
    // faded once.
    let (light, cover) = accumulator.pixel(4, 5);
    assert!((light[0] - half_over(stub)[0]).abs() < 1e-6 && (cover - 1.0).abs() < 1e-6);
    // Elsewhere each is half over what is under it.
    let (light, cover) = accumulator.pixel(4, 3);
    assert!((light[0] - half_over(stub)[0]).abs() < 1e-6 && (cover - 1.0).abs() < 1e-6);
    let (light, cover) = accumulator.pixel(2, 5);
    assert!((light[0] - 0.5 * link.red).abs() < 1e-6 && (cover - 0.5).abs() < 1e-6);
    // Lines that fade apart are laid one over the other.
    let mut inks = inks;
    inks[2].opacity = 0.25;
    let mut accumulator = Accumulator::new(8, 8);
    paint(&inks[1..], mapping, &mut accumulator);
    let (light, cover) = accumulator.pixel(4, 5);
    let expected = 0.25 * stub.red + 0.75 * 0.5 * link.red;
    assert!((light[0] - expected).abs() < 1e-6 && (cover - 0.625).abs() < 1e-6);
}

#[test]
fn a_step_lights_its_substitution_over_carried_colours_and_settles_back_into_them() {
    let mut store = TermStore::new();
    let steps = steps(&mut store, "λz. (λx. x (z x)) (λy. y)");
    let (before, after, provenance) = &steps[0];
    let (part, rest) = (Rgb::of_hue(Hue::new(200.0).unwrap()), Rgb::grey(0.6));
    // The argument, `λy. y`, carried in the colour of its part.
    let mut initial = vec![rest; before.places().len()];
    let at = provenance.argument().index();
    initial[at..before.place(provenance.argument()).end.index()].fill(part);
    let colours =
        StepColours { carried: Some(initial.clone()), copies: CopyTint::Mix, ..colours() };
    let (variable, argument) = (colours.redex.unwrap(), colours.argument.unwrap());
    let landing = colours.arrival(Arrival::Copy { copy: 0 });
    let tween = Tween::new((before, after), provenance, &initial, &colours);
    let timing = Timing::new(Motion::DEFAULT);
    let worn = |within: f64| {
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        inks.iter().map(|ink| ink.colour).collect::<Vec<Rgb>>()
    };
    let count =
        |colours: &[Rgb], colour: Rgb| colours.iter().filter(|&&worn| worn == colour).count();
    // At rest as the step starts, in the colours the lines carry.
    let resting = worn(0.0);
    assert!(count(&resting, part) > 0);
    assert!(resting.iter().all(|colour| [part, rest].contains(colour)), "{resting:?}");
    // Lit as the morph starts: the argument blue, its places red, the rest
    // in the colours it carries.
    let start = worn(timing.start);
    assert!(count(&start, argument) > 0 && count(&start, variable) > 0);
    assert_eq!(count(&start, part), 0);
    assert!(start.iter().all(|colour| [argument, variable, rest].contains(colour)));
    // Landed, the two copies of `λy. y` and the places they fill are
    // purple, and nothing is lit.
    let landed = worn(timing.end);
    assert!(count(&landed, landing) >= 4, "{landed:?}");
    assert_eq!(count(&landed, argument) + count(&landed, variable), 0);
    // At its end, they are back at rest in the colour of the part they
    // carry.
    let settled = worn(1.0);
    assert!(count(&settled, part) >= 4);
    assert!(settled.iter().all(|colour| [part, rest].contains(colour)), "{settled:?}");
}

#[test]
fn a_step_colours_its_link_its_binder_and_its_occurrences_apart() {
    let mut store = TermStore::new();
    let steps = steps(&mut store, "(λx. x x) (λy. y)");
    let (before, after, provenance) = &steps[0];
    let hue = |degrees| Rgb::of_hue(Hue::new(degrees).unwrap());
    let (red, yellow, green, blue) = (hue(0.0), hue(60.0), hue(120.0), hue(220.0));
    let lit = StepColours {
        redex: Some(red),
        binder: Some(yellow),
        link: Some(green),
        argument: Some(blue),
        contractum: None,
        ..colours()
    };
    let tween = Tween::new((before, after), provenance, &resting(&lit, before), &lit);
    let timing = Timing::new(Motion::DEFAULT);
    let mut inks = Vec::new();
    tween.inks(timing.start, &timing, &mut inks);
    let colour_of = |inks: &[Ink], wanted: &dyn Fn(Segment) -> bool| -> Vec<Rgb> {
        inks.iter().filter(|ink| wanted(ink.segment())).map(|ink| ink.colour).collect()
    };
    let link = |segment| matches!(segment, Segment::Across { row, .. } if row == 4.5);
    assert_eq!(colour_of(&inks, &link), [green]);
    // The binder's line at the top is yellow; the argument's, at the top
    // too, is blue.
    let tops = |segment| matches!(segment, Segment::Across { row, .. } if row == 0.5);
    let tops = colour_of(&inks, &tops);
    assert_eq!(tops.iter().filter(|&&colour| colour == yellow).count(), 2, "{tops:?}");
    assert!(tops.contains(&blue) && tops.len() == 3, "{tops:?}");
    // The occurrences are red, each down to a unit above the body's link,
    // and only they are: the first's line goes on, past the redex's link,
    // plain.
    let occurrences = |segment| {
        matches!(segment, Segment::Down { column, top, .. }
            if (column == 1.5 || column == 5.5) && top == 1.0)
    };
    assert_eq!(colour_of(&inks, &occurrences), [red, red]);
    let own = |segment| segment == Segment::Down { column: 1.5, top: 1.0, bottom: 2.0 };
    assert_eq!(colour_of(&inks, &own), [red]);
    let below = |segment| segment == Segment::Down { column: 1.5, top: 2.0, bottom: 7.0 };
    assert_eq!(colour_of(&inks, &below), [lit.plain]);
    assert_eq!(inks.iter().filter(|ink| ink.colour == red).count(), 2);
    // Without colours of their own, the binder is the redex's and the
    // link is plain.
    let plain = StepColours { redex: Some(red), ..colours() };
    let link_position = provenance.redex();
    assert_eq!(plain.of(provenance, link_position), plain.plain);
    assert_eq!(plain.of(provenance, Position(link_position.0 + 1)), red);
    let tween = Tween::new((before, after), provenance, &resting(&plain, before), &plain);
    inks.clear();
    tween.inks(timing.start, &timing, &mut inks);
    assert_eq!(colour_of(&inks, &link), [plain.plain]);
}

#[test]
fn an_outline_frames_the_lines_that_change_and_draws_the_middle_of_those_that_stretch() {
    // In a step, the copies, the occurrences and the binder change, and
    // lines that only move as they are do not.
    let mut store = TermStore::new();
    let colours = colours();
    let tweens = tweens(&mut store, "λz. (λx. x x) (λy. z y)", &colours);
    let timing = Timing::new(Motion::DEFAULT);
    let mut inks = Vec::new();
    tweens[0].inks(0.5, &timing, &mut inks);
    assert!(inks.iter().any(|ink| ink.changing) && inks.iter().any(|ink| !ink.changing));
    assert!(inks.iter().filter(|ink| !ink.changing).all(|ink| ink.colour == colours.plain));
    assert!(
        inks.iter()
            .filter(|ink| ink.from.length() != ink.to.length() || ink.colour != colours.plain)
            .all(|ink| ink.changing)
    );
    // A line that stretches is framed with its middle along it, one that
    // only turns colour is framed alone, and one that stays is not.
    let (plain, red) = (colours.plain, Rgb::of_hue(Hue::new(0.0).unwrap()));
    let down = |top, bottom| Segment::Down { column: 2.5, top, bottom };
    let stretching = Ink {
        to: down(1.0, 7.0),
        progress: 0.5,
        changing: true,
        ..Ink::resting(down(1.0, 3.0), plain, 1.0, false)
    };
    let turning = Ink {
        changing: true,
        ..Ink::resting(Segment::Across { row: 8.5, left: 1.0, right: 6.0 }, red, 1.0, false)
    };
    let staying =
        Ink::resting(Segment::Down { column: 8.5, top: 1.0, bottom: 6.0 }, plain, 1.0, false);
    let mapping = Mapping { left: 0.0, top: 0.0, across: 9.0, down: 10.0 };
    let mut accumulator = Accumulator::new(100, 100);
    outline(&[stretching, turning, staying], Motion::OUTLINE, mapping, &mut accumulator);
    let green = |column, row| {
        let (light, cover) = accumulator.pixel(column, row);
        (cover - 1.0).abs() < 1e-6 && (light[1] - 1.0).abs() < 1e-6 && light[0].abs() < 1e-6
    };
    let empty = |column, row| accumulator.pixel(column, row).1.abs() < 1e-6;
    // From columns 18 to 27 and rows 10 to 50, its middle in column 22.
    for (column, row) in [(18, 10), (26, 10), (18, 49), (26, 49), (18, 30), (26, 30), (22, 30)] {
        assert!(green(column, row), "({column}, {row})");
    }
    for (column, row) in [(20, 30), (24, 30), (17, 30), (27, 30), (22, 50)] {
        assert!(empty(column, row), "({column}, {row})");
    }
    // From columns 9 to 54 and rows 80 to 90, no middle.
    for (column, row) in [(9, 80), (53, 89), (30, 80), (30, 89), (9, 85), (53, 85)] {
        assert!(green(column, row), "({column}, {row})");
    }
    assert!(empty(30, 84) && empty(30, 85));
    for row in 0..100 {
        assert!((70..85).all(|column| empty(column, row)), "{row}");
    }
}

#[test]
fn a_redex_s_link_lights_up_in_its_colour_and_turns_back_to_rest_as_it_fades_beside_its_line() {
    let mut store = TermStore::new();
    let term = parse("(λx. x x) (λy. y)", &mut store).unwrap();
    let step = step(&mut store, term);
    let (before, after) = (tree(&store, term), tree(&store, step.term));
    let provenance = Provenance::new(&before, &after, step.redex, step.contractum).unwrap();
    let yellow = Rgb::of_hue(Hue::new(55.0).unwrap());
    let colours = StepColours { link: Some(yellow), contractum: None, ..colours() };
    let arrived = resting(&colours, &before);
    let tween = Tween::new((&before, &after), &provenance, &arrived, &colours);
    let timing = Timing::new(Motion::DEFAULT);
    // The link starts on the row 4.5, from the right edge of the line it
    // hangs on, the first occurrence's, in column 1.5, whose right edge
    // is 2.0.
    let link = |within: f64| {
        let mut inks = Vec::new();
        tween.inks(within, &timing, &mut inks);
        let drawn = Segment::Across { row: 4.5, left: 2.0, right: 10.0 };
        inks.into_iter().find(|ink| ink.from == drawn)
    };
    let colour = |within: f64| link(within).map(|ink| ink.colour);
    // Plain at rest as the step starts, lit in its colour as the morph
    // starts, part of the way back as it goes, and drawn no more once it
    // has gone.
    assert_eq!(colour(0.0), Some(colours.plain));
    assert_eq!(colour(timing.start), Some(yellow));
    let middle = (timing.start + timing.end) / 2.0;
    let turned = timing.progress(middle) as f32;
    let between = colour(middle).unwrap();
    assert_eq!(between, yellow.blended(colours.plain, turned));
    assert!(link(timing.end).is_none());
    // Its colour goes to the plain one as it goes: nearly there just before
    // the end.
    let late = timing.start + (timing.end - timing.start) * 0.999;
    let nearly = colour(late).unwrap();
    let distance = |one: Rgb, other: Rgb| {
        (one.red - other.red).abs()
            + (one.green - other.green).abs()
            + (one.blue - other.blue).abs()
    };
    assert!(distance(nearly, colours.plain) < 0.01, "{nearly:?}");
    // Never over the line it hangs on: its left end at that line's right
    // edge on every frame, the line staying in its column.
    for sample in 0..=40 {
        let within = f64::from(sample) / 40.0;
        if let Some(ink) = link(within) {
            let ((left, _), _) = ink.segment().ends();
            assert!((left - 2.0).abs() < 1e-9, "{left} at {within}");
        }
    }
}
