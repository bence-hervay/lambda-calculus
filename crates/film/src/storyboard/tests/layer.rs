//! Reading a layer: its source and engine, its steps and beats, its style
//! and marks, and its place.

use super::*;

#[test]
fn a_layer_belongs_to_a_shot_above_it_and_needs_a_source() {
    let (kind, _) = failure(&format!("{FILM}layer a/b\n    source term \"x\"\nshot a 1s\n"));
    assert_eq!(kind, StoryboardErrorKind::Undefined { what: "shot", name: "a".into() });
    let (kind, _) = failure(&format!("{FILM}shot a 1s\nlayer ab\n"));
    assert!(matches!(kind, StoryboardErrorKind::Expected { expected: "shot/name", .. }));
    let (kind, at) = failure(&format!("{FILM}shot a 1s\nlayer a/b\n    steps hold\n"));
    assert_eq!((kind, at), (StoryboardErrorKind::Required("source"), Location::new(3, 1)));
    let (kind, _) = failure(&format!(
        "{FILM}shot a 1s\nlayer a/b\n    source term \"x\"\n    source term \"y\"\n"
    ));
    assert_eq!(kind, StoryboardErrorKind::Repeated("source"));
    let (kind, _) = failure(&format!("{FILM}shot a 1s\nlayer a/b\n    source same a/c\n"));
    assert_eq!(kind, StoryboardErrorKind::Undefined { what: "layer", name: "a/c".into() });
    let (kind, _) = failure(&format!("{FILM}shot a 1s\nlayer a/b\n    source term x\n"));
    assert!(matches!(kind, StoryboardErrorKind::Expected { expected: "the term, quoted", .. }));
}

#[test]
fn marks_need_a_hue_and_cameras_need_marks() {
    let layer = format!("{FILM}shot a 4s\nlayer a/b\n    source term \"x\"\n");
    let (kind, at) = failure(&format!("{layer}    mark redex redex\n"));
    assert_eq!(kind, StoryboardErrorKind::Undefined { what: "hue", name: "redex".into() });
    assert_eq!(at, Location::new(5, 10));
    let (kind, _) =
        failure(&format!("{layer}    mark r redex hue 30\n    mark r argument hue 40\n"));
    assert_eq!(kind, StoryboardErrorKind::Duplicate { what: "mark", name: "r".into() });
    let (kind, _) = failure(&format!("{layer}    mark r sometimes hue 30\n"));
    assert_eq!(
        kind,
        StoryboardErrorKind::UnknownDirective { entry: "mark", found: "sometimes".into() }
    );
    let (kind, _) = failure(&format!("{layer}    camera at 1s fit mark nowhere\n"));
    assert_eq!(kind, StoryboardErrorKind::Undefined { what: "mark", name: "nowhere".into() });
}

#[test]
fn a_step_s_binder_and_link_can_be_marked_apart_from_its_redex() {
    let source = format!(
        "{FILM}palette\n    binder 55  link 130\nshot a 4s\nlayer a/b\n    source term \"x\"\n    \
         mark v redex hue 0\n    mark binder binder\n    mark link link\n"
    );
    let board = read(&source).unwrap();
    let rules: Vec<&MarkRule> = board.layers[0].marks.iter().map(|mark| &mark.rule).collect();
    assert_eq!(rules, [&MarkRule::Redex, &MarkRule::Binder, &MarkRule::Link]);
    let layer = format!("{FILM}shot a 4s\nlayer a/b\n    source term \"x\"\n");
    let (kind, _) = failure(&format!("{layer}    mark l links hue 30\n"));
    assert_eq!(
        kind,
        StoryboardErrorKind::UnknownDirective { entry: "mark", found: "links".into() }
    );
}

#[test]
fn engines_and_steps_are_checked() {
    let layer = format!("{FILM}shot a 4s\nlayer a/b\n    source term \"x\"\n");
    let (kind, _) = failure(&format!("{layer}    engine stepper call-by-name\n"));
    assert!(matches!(kind, StoryboardErrorKind::Expected { .. }));
    let (kind, _) = failure(&format!("{layer}    engine turbine\n"));
    assert_eq!(
        kind,
        StoryboardErrorKind::UnknownDirective { entry: "engine", found: "turbine".into() }
    );
    let (kind, _) = failure(&format!("{layer}    steps each 0s\n"));
    assert!(matches!(kind, StoryboardErrorKind::OutOfRange { .. }));
    let (kind, _) = failure(&format!("{layer}    steps sometimes\n"));
    assert_eq!(
        kind,
        StoryboardErrorKind::UnknownDirective { entry: "steps", found: "sometimes".into() }
    );
    let (kind, _) = failure(&format!("{layer}    steps per-frame\n"));
    assert_eq!(kind, StoryboardErrorKind::Missing("a count"));
    let same = format!(
        "{FILM}shot a 4s\nlayer a/b\n    source term \"x\"\nlayer a/c\n    source same a/b\n    engine stepper\n"
    );
    assert!(matches!(failure(&same).0, StoryboardErrorKind::Unexpected(_)));
}

#[test]
fn a_style_of_motion_can_frame_the_lines_that_change() {
    let layer =
        format!("{FILM}palette\n    check 200\nshot a 4s\nlayer a/b\n    source term \"x\"\n");
    let outline =
        |text: &str| match read(&format!("{layer}    style {text}\n")).unwrap().layers[0].style {
            StepStyle::Move(motion) => motion.outline,
            StepStyle::Fade => panic!("a motion"),
        };
    assert_eq!(Motion::DEFAULT.outline, None);
    assert_eq!(outline("move"), None);
    assert_eq!(outline("move outline changing"), Some(Motion::OUTLINE));
    assert_eq!(outline("move hold 40% linear outline changing"), Some(Motion::OUTLINE));
    let magenta = Some(Rgb { red: 1.0, green: 0.0, blue: 1.0 });
    assert_eq!(outline("move tint keep outline changing #ff00ff"), magenta);
    let check = Some(Rgb::of_hue(Hue::new(200.0).unwrap()));
    assert_eq!(outline("move outline changing check"), check);
    assert_eq!(
        failure(&format!("{layer}    style move outline\n")).0,
        StoryboardErrorKind::Missing("changing")
    );
    assert_eq!(
        failure(&format!("{layer}    style move outline everything\n")).0,
        StoryboardErrorKind::UnknownDirective { entry: "outline", found: "everything".into() }
    );
    assert_eq!(
        failure(&format!("{layer}    style move outline changing #ff00ff linear\n")).0,
        StoryboardErrorKind::Unexpected("linear".into())
    );
}

#[test]
fn a_style_of_motion_takes_a_hold_and_an_easing() {
    let layer = format!("{FILM}shot a 4s\nlayer a/b\n    source term \"x\"\n");
    let style =
        |text: &str| read(&format!("{layer}    style {text}\n")).map(|board| board.layers[0].style);
    assert_eq!(style("fade").unwrap(), StepStyle::Fade);
    assert_eq!(style("move").unwrap(), StepStyle::Move(Motion::DEFAULT));
    assert_eq!(Motion::DEFAULT.easing, Easing::Smoother);
    let StepStyle::Move(motion) = style("move hold 10%").unwrap() else { panic!("a motion") };
    assert_eq!((motion.hold, motion.easing), (0.1, Easing::Smoother));
    let StepStyle::Move(motion) = style("move linear").unwrap() else { panic!("a motion") };
    assert_eq!((motion.hold, motion.easing), (Motion::DEFAULT.hold, Easing::Linear));
    assert_eq!(Motion::DEFAULT.copies, CopyTint::Mix);
    let StepStyle::Move(motion) = style("move hold 30% tint keep expo-in").unwrap() else {
        panic!("a motion")
    };
    assert_eq!((motion.hold, motion.copies, motion.easing), (0.3, CopyTint::Keep, Easing::ExpoIn));
    // A hold is no longer before or after the morph, but around it.
    assert!(read(&format!("{layer}    style move hold 30% after\n")).is_err());
    // A hold is a part of the step, leaving room for the morph.
    assert!(matches!(
        failure(&format!("{layer}    style move hold 0.9s\n")).0,
        StoryboardErrorKind::Expected { .. }
    ));
    assert!(matches!(
        failure(&format!("{layer}    style move hold 100%\n")).0,
        StoryboardErrorKind::OutOfRange { what: "the part of a step it is held", .. }
    ));
    assert!(matches!(
        failure(&format!("{layer}    style move tint blue\n")).0,
        StoryboardErrorKind::UnknownName(_)
    ));
    assert_eq!(
        failure(&format!("{layer}    style move tint\n")).0,
        StoryboardErrorKind::Missing("mix or keep")
    );

    assert_eq!(
        failure(&format!("{layer}    style move hold\n")).0,
        StoryboardErrorKind::Missing("the part of a step it is held")
    );
    assert!(matches!(
        failure(&format!("{layer}    style move hold quickly\n")).0,
        StoryboardErrorKind::Expected { .. }
    ));
    // The phases of old are no easings.
    for text in ["bouncy", "travel 1s"] {
        assert!(matches!(
            failure(&format!("{layer}    style move {text}\n")).0,
            StoryboardErrorKind::UnknownName(_)
        ));
    }
    assert_eq!(
        failure(&format!("{layer}    style move linear smoother\n")).0,
        StoryboardErrorKind::Unexpected("smoother".into())
    );
    assert_eq!(
        failure(&format!("{layer}    style morph\n")).0,
        StoryboardErrorKind::UnknownDirective { entry: "style", found: "morph".into() }
    );
    assert_eq!(
        failure(&format!("{layer}    style fade\n    style move\n")).0,
        StoryboardErrorKind::Repeated("style")
    );
}

#[test]
fn exhibits_machines_tints_and_cells_are_read_and_checked() {
    let shot = format!("{FILM}palette\n    softmax 190\nshot a 4s\n");
    let board = read(&format!(
        "{shot}layer a/b\n    source exhibit softmax\n    engine machine copy-limit 0\n    tint softmax\n    place cell 2,3 of 4x3\n    steps fill ease-in over 2s\n"
    ))
    .unwrap();
    let layer = &board.layers[0];
    assert_eq!(
        layer.source,
        SourceSpec::Exhibit {
            name: "softmax".into(),
            engine: Engine::Machine(lambda_reduce::CopiedValues::NONE)
        }
    );
    assert_eq!(
        layer.tint,
        Some(crate::colour::Rgb::of_hue(crate::colour::Hue::new(190.0).unwrap()))
    );
    assert_eq!(layer.place, Place::Cell { column: 1, row: 2, columns: 4, rows: 3 });
    assert_eq!(
        layer.steps,
        StepsSpec::Fill {
            easing: Easing::EaseIn,
            over: Some(crate::time::Seconds::new(2.0).unwrap())
        }
    );
    // An exhibit is reduced by the machine unless the layer says otherwise.
    let board =
        read(&format!("{shot}layer a/b\n    source exhibit not-true\n    tint #ff0000\n")).unwrap();
    assert_eq!(
        board.layers[0].source,
        SourceSpec::Exhibit {
            name: "not-true".into(),
            engine: Engine::Machine(lambda_reduce::CopiedValues::DEFAULT)
        }
    );
    assert_eq!(board.layers[0].tint, Some(crate::colour::Rgb::from_srgb8(255, 0, 0)));

    let layer = format!("{shot}layer a/b\n    source term \"x\"\n");
    assert_eq!(
        failure(&format!("{shot}layer a/b\n    source exhibit everything\n")),
        (
            StoryboardErrorKind::Undefined { what: "exhibit", name: "everything".into() },
            Location::new(6, 20)
        )
    );
    assert!(matches!(
        failure(&format!("{layer}    place cell 5,1 of 4x3\n")).0,
        StoryboardErrorKind::OutOfRange { what: "a cell", .. }
    ));
    assert!(matches!(
        failure(&format!("{layer}    place cell 1,1 of 0x3\n")).0,
        StoryboardErrorKind::OutOfRange { what: "the sides of a grid", .. }
    ));
    assert_eq!(
        failure(&format!("{layer}    place cell 1,1 4x3\n")).0,
        StoryboardErrorKind::Expected { expected: "of", found: "4x3".into() }
    );
    assert!(matches!(
        failure(&format!("{layer}    place cell first of 4x3\n")).0,
        StoryboardErrorKind::Expected { .. }
    ));
    assert!(matches!(
        failure(&format!("{layer}    engine machine copy-limit lots\n")).0,
        StoryboardErrorKind::Expected { .. }
    ));
    assert!(matches!(
        failure(&format!("{layer}    tint chartreuse\n")).0,
        StoryboardErrorKind::Expected { .. } | StoryboardErrorKind::Undefined { .. }
    ));
    assert_eq!(
        failure(&format!("{layer}    steps fill over\n")).0,
        StoryboardErrorKind::Missing("a time")
    );
}

#[test]
fn beats_are_read_in_order_and_take_the_place_of_steps() {
    let layer = "shot a 10s\nlayer a/b\n    source term \"x\"\n";
    let board = read(&format!(
        "{FILM}{layer}    beat 0s at 0\n    beat 2s at start sample_logits ease-in\n    beat 4s at end sample_logits 3\n    beat 9s at all linear\n    beat 9.5s at 0 exp first 3s double 1.4s\n"
    ))
    .unwrap();
    let beats = &board.layers[0].beats;
    let at = |time: f64| crate::time::Seconds::new(time).unwrap();
    assert_eq!(
        beats,
        &[
            Beat {
                at: at(0.0),
                position: BeatPosition::Steps(0),
                pace: Pace::Eased(Easing::Smoother)
            },
            Beat {
                at: at(2.0),
                position: BeatPosition::Start { component: "sample_logits".into(), nth: 1 },
                pace: Pace::Eased(Easing::EaseIn),
            },
            Beat {
                at: at(4.0),
                position: BeatPosition::End { component: "sample_logits".into(), nth: 3 },
                pace: Pace::Eased(Easing::Smoother),
            },
            Beat { at: at(9.0), position: BeatPosition::All, pace: Pace::Eased(Easing::Linear) },
            Beat {
                at: at(9.5),
                position: BeatPosition::Steps(0),
                pace: Pace::Exponential { first: at(3.0), double: at(1.4) },
            },
        ]
    );
    let with = |lines: &str| failure(&format!("{FILM}{layer}{lines}"));
    assert!(matches!(
        with("    beat 2s at 0\n    beat 1s at 5\n").0,
        StoryboardErrorKind::OutOfRange { what: "the time of a beat", .. }
    ));
    assert_eq!(
        with("    beat 2s 0\n").0,
        StoryboardErrorKind::Expected { expected: "at", found: "0".into() }
    );
    // An exponential pace takes the time of its first step and the time
    // its rate doubles in, both more than none.
    assert_eq!(
        with("    beat 2s at all exp double 1s\n").0,
        StoryboardErrorKind::Expected { expected: "first", found: "double".into() }
    );
    assert_eq!(with("    beat 2s at all exp first 3s\n").0, StoryboardErrorKind::Missing("double"));
    assert!(matches!(
        with("    beat 2s at all exp first 0s double 1s\n").0,
        StoryboardErrorKind::OutOfRange { .. }
    ));
    assert!(matches!(
        with("    beat 2s at all exp first 3s double fast\n").0,
        StoryboardErrorKind::Expected { .. }
    ));
    assert!(matches!(
        with("    beat 2s at end sample_logits 0\n").0,
        StoryboardErrorKind::OutOfRange { what: "which application", .. }
    ));
    assert!(matches!(
        with("    beat 11s at 0\n").0,
        StoryboardErrorKind::OutOfRange { what: "a time in a shot", .. }
    ));
    assert!(matches!(
        with("    steps fill\n    beat 1s at all\n").0,
        StoryboardErrorKind::Unexpected(_)
    ));
}

#[test]
fn a_layer_flies_onto_a_region_an_earlier_layer_of_its_shot_colours() {
    let run = "run stories\n    model m.bin\n    tokenizer t.bin\n";
    let whole = "shot a 3s\nlayer a/whole\n    source run stories\n    region attention hue 230\n";
    let cell = "layer a/cell\n    source term \"x\"\n";
    let board = read(&format!(
        "{FILM}{run}{whole}{cell}    fly at 0.5s over 2s to a/whole attention linear\n"
    ))
    .unwrap();
    let flight = board.layers[1].fly.expect("a flight");
    assert_eq!(flight.to, LayerIndex(0));
    assert_eq!(flight.region, RunRegion::Attention);
    assert_eq!((flight.at.get(), flight.over.get()), (0.5, 2.0));
    assert_eq!(flight.easing, Easing::Linear);
    assert_eq!(board.layers[0].fly, None);
    // Malformed: words missing, a layer not earlier in the shot, a region
    // the layer does not colour, a flight given twice.
    let with = |line: &str| failure(&format!("{FILM}{run}{whole}{cell}    {line}\n")).0;
    assert!(matches!(
        with("fly 0.5s over 2s to a/whole attention"),
        StoryboardErrorKind::Expected { expected: "at", .. }
    ));
    assert!(matches!(
        with("fly at 0.5s 2s to a/whole attention"),
        StoryboardErrorKind::Expected { expected: "over", .. }
    ));
    assert!(matches!(
        with("fly at 0.5s over 2s a/whole attention"),
        StoryboardErrorKind::Expected { expected: "to", .. }
    ));
    assert!(matches!(
        with("fly at 0.5s over 2s to a/later attention"),
        StoryboardErrorKind::Undefined { .. }
    ));
    assert!(matches!(
        with("fly at 0.5s over 2s to a/whole page"),
        StoryboardErrorKind::Unexpected(_)
    ));
    assert!(matches!(
        with("fly at 4s over 2s to a/whole attention"),
        StoryboardErrorKind::OutOfRange { .. }
    ));
    assert!(matches!(
        with(
            "fly at 0.5s over 2s to a/whole attention\n    fly at 1s over 1s to a/whole attention"
        ),
        StoryboardErrorKind::Repeated("fly")
    ));
    // A layer of another shot is not one to fly to.
    let other = "shot b 1s\nlayer b/cell\n    source term \"x\"\n    fly at 0s over 1s to a/whole attention\n";
    assert!(matches!(
        failure(&format!("{FILM}{run}{whole}{other}")).0,
        StoryboardErrorKind::Undefined { .. }
    ));
}

#[test]
fn a_pace_ends_each_application_in_a_part_of_the_time_of_the_one_before() {
    let run = "run stories\n    model m.bin\n    tokenizer t.bin\n";
    let layer = "shot a 30s\nlayer a/whole\n    source run stories\n    beat 0s at 0\n";
    let board = read(&format!(
        "{FILM}{run}{layer}    pace end step 1 at 8s first 4s ratio 50% floor 0.5s\n    beat 20s at all\n"
    ))
    .unwrap();
    let beats: Vec<(f64, BeatPosition)> =
        board.layers[0].beats.iter().map(|beat| (beat.at.get(), beat.position.clone())).collect();
    let end = |nth| BeatPosition::End { component: "step".into(), nth };
    assert_eq!(
        beats,
        [
            (0.0, BeatPosition::Steps(0)),
            (8.0, end(1)),
            (12.0, end(2)),
            (14.0, end(3)),
            (15.0, end(4)),
            (15.5, end(5)),
            (20.0, BeatPosition::All),
        ]
    );
    // Each on the film's easing, as it names none.
    let paced = &board.layers[0].beats[1..6];
    assert!(paced.iter().all(|beat| beat.pace == Pace::Eased(board.film.tempo.easing)));
    let with = |line: &str| failure(&format!("{FILM}{run}{layer}    {line}\n")).0;
    assert!(matches!(
        with("pace end step 1 at 8s first 4s ratio 100% floor 1s"),
        StoryboardErrorKind::OutOfRange { .. }
    ));
    assert!(matches!(
        with("pace end step 1 at 8s first 4s floor 1s"),
        StoryboardErrorKind::Expected { expected: "ratio", .. }
    ));
    assert!(matches!(
        with("pace end step 1 at 28s first 4s ratio 50% floor 1s"),
        StoryboardErrorKind::OutOfRange { .. }
    ));
    assert!(matches!(
        with("pace start step 1 at 8s first 4s ratio 50% floor 1s"),
        StoryboardErrorKind::UnknownDirective { .. }
    ));
}

#[test]
fn a_close_up_holds_three_quarters_of_a_second_and_a_card_reduces_in_one_smootherstep() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("storyboards");
    let board = |name: &str| read(&std::fs::read_to_string(directory.join(name)).unwrap()).unwrap();
    let hold = |layer: &Layer| match layer.style {
        StepStyle::Move(motion) => (motion.hold, motion.easing),
        StepStyle::Fade => panic!("{} moves", layer.name),
    };
    // The close-up: a step every 3 s, a quarter of it held, 0.75 s.
    let close_up = &board("church-add.film").layers[0];
    let StepsSpec::Each(step) = close_up.steps else { panic!("a step every so often") };
    let (part, easing) = hold(close_up);
    assert_eq!((step.get(), part * step.get(), easing), (3.0, 0.75, Easing::Smoother));
    // Every card: its reduction one smootherstep from its first state to
    // its last, every step in it holding a sixth of its time around one
    // smootherstep morph.
    let stories = board("stories.film");
    let mut cards = 0;
    for layer in stories.layers.iter().filter(|layer| layer.card.is_some()) {
        let Some(at) = layer.beats.iter().position(|beat| beat.position == BeatPosition::All)
        else {
            continue;
        };
        assert_eq!(layer.beats[at - 1].position, BeatPosition::Steps(0), "{}", layer.name);
        assert_eq!(layer.beats[at].pace, Pace::Eased(Easing::Smoother), "{}", layer.name);
        let (part, easing) = hold(layer);
        assert_eq!(easing, Easing::Smoother, "{}", layer.name);
        assert!((part - 1.0 / 6.0).abs() < 1e-4, "{}", layer.name);
        cards += 1;
    }
    assert_eq!(cards, 8);
}
