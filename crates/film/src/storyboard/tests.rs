use lambda_library::components::display::interleaved::Cycles;
use lambda_reduce::Strategy;
use lambda_syntax::Location;

use super::*;
use crate::colour::{Hue, Rgb};
use crate::picture::PictureBox;
use crate::time::{Easing, Seconds};

const GOOD: &str = "\
-- Church addition, one beta-step at a time.
film 1920x1080 60fps
    background #06060a
    font       unscii-8 scale 3
    counter    bottom-right

palette
    redex 330  argument 190
    contractum 50

shot add 8s
shot rest 2s

layer add/main
    source  term \"church_add (λf x. f (f x)) (λf x. f x)\"
    engine  stepper normal-order
    steps   each 0.8s
    fade    0.4s ease-in-out
    style   move hold 25% smoother
    mark    redex redex
    mark    argument argument hue 200
    camera  at 0s fit whole keep margin 8%
    camera  at 2s fit mark redex squeeze 4x expo-in-out over 1s
    caption 0.3s..7.5s \"2 + 1\" top

layer rest/main
    source  same add/main
    steps   fill ease-in
    place   inset top-right 30%
    appear  at 0.5s fade 250ms
";

#[test]
fn a_storyboard_reads_into_its_parts() {
    let storyboard = read(GOOD).unwrap();
    assert_eq!(storyboard.film.size, FrameSize { width: 1920, height: 1080 });
    assert_eq!(storyboard.film.rate.get(), 60);
    assert_eq!(storyboard.film.text_scale, 3);
    assert_eq!(storyboard.film.counter, Some(Counter { corner: Corner::BottomRight, scale: 3 }));
    assert_eq!(storyboard.palette.hue("argument").unwrap().get(), 190.0);
    assert_eq!(storyboard.shots.len(), 2);
    assert_eq!(storyboard.shots[1].start.get(), 8.0);
    assert_eq!(storyboard.length().get(), 10.0);
    let main = &storyboard.layers[0];
    assert_eq!(main.name, "add/main");
    assert_eq!(
        main.source,
        SourceSpec::Term {
            text: "church_add (λf x. f (f x)) (λf x. f x)".into(),
            engine: Engine::Stepper(Strategy::NormalOrder),
        }
    );
    assert_eq!(main.steps, StepsSpec::Each(crate::time::Seconds::new(0.8).unwrap()));
    assert_eq!(main.marks.len(), 2);
    assert_eq!(main.marks[1].rule, MarkRule::Argument);
    assert_eq!(
        main.marks[1].colour,
        crate::colour::Rgb::of_hue(crate::colour::Hue::new(200.0).unwrap())
    );
    assert_eq!(main.cameras.len(), 2);
    assert_eq!(main.cameras[1].target, CameraTarget::Mark("redex".into()));
    assert_eq!(main.cameras[1].fit, Fit::Squeeze(4.0));
    assert_eq!(main.cameras[1].easing, Easing::ExpoInOut);
    assert_eq!(main.cameras[1].over.get(), 1.0);
    assert_eq!(main.captions[0].text, "2 + 1");
    let StepStyle::Move(motion) = main.style else { panic!("a motion: {:?}", main.style) };
    assert_eq!(motion.hold, 0.25);
    assert_eq!(motion.easing, Easing::Smoother);
    let rest = &storyboard.layers[1];
    assert_eq!(rest.source, SourceSpec::Same(LayerIndex(0)));
    assert_eq!(rest.steps, StepsSpec::Fill { easing: Easing::EaseIn, over: None });
    assert_eq!(rest.place, Place::Inset { corner: Corner::TopRight, fraction: 0.3, height: None });
    assert_eq!(rest.appearance.fade.get(), 0.25);
    // A layer that says no style moves its steps.
    assert_eq!(rest.style, StepStyle::Move(Motion::DEFAULT));
    // A layer with no camera looks at the whole.
    assert_eq!(rest.cameras[0].target, CameraTarget::Whole);
}

/// The error `source` gives, and the line and column it is at.
fn failure(source: &str) -> (StoryboardErrorKind, Location) {
    let error = read(source).unwrap_err();
    (error.kind.clone(), error.span.location(source))
}

const FILM: &str = "film 1920x1080 60fps\n";

#[test]
fn a_storyboard_must_start_with_its_film() {
    assert_eq!(failure("").0, StoryboardErrorKind::NoFilm);
    assert_eq!(failure("shot a 1s\n"), (StoryboardErrorKind::NoFilm, Location::new(1, 1)));
    let twice = format!("{FILM}film 1920x1080 60fps\n");
    assert_eq!(
        failure(&twice),
        (StoryboardErrorKind::Repeated("the film entry"), Location::new(2, 1))
    );
    assert_eq!(failure(FILM).0, StoryboardErrorKind::NoShots);
}

#[test]
fn the_film_line_wants_a_size_and_a_rate() {
    let (kind, at) = failure("film 1920x1080\nshot a 1s\n");
    assert_eq!((kind, at), (StoryboardErrorKind::Missing("the frame rate"), Location::new(1, 15)));
    let (kind, at) = failure("film 1920x1081 60fps\n");
    assert!(matches!(kind, StoryboardErrorKind::OutOfRange { .. }));
    assert_eq!(at, Location::new(1, 6));
    let (kind, at) = failure("film 1920x1080 60fps loud\n");
    assert_eq!((kind, at), (StoryboardErrorKind::Unexpected("loud".into()), Location::new(1, 22)));
}

#[test]
fn unknown_entries_and_directives_are_named_where_they_stand() {
    let (kind, at) = failure(&format!("{FILM}scene a 1s\n"));
    assert_eq!(
        (kind, at),
        (StoryboardErrorKind::UnknownEntry("scene".into()), Location::new(2, 1))
    );
    let (kind, at) = failure(&format!("{FILM}    volume 11\nshot a 1s\n"));
    assert_eq!(
        (kind, at),
        (
            StoryboardErrorKind::UnknownDirective { entry: "film", found: "volume".into() },
            Location::new(2, 5)
        )
    );
    let source = format!("{FILM}shot a 1s\nlayer a/b\n    source term \"x\"\n    zoom 3\n");
    let (kind, at) = failure(&source);
    assert_eq!(
        (kind, at),
        (
            StoryboardErrorKind::UnknownDirective { entry: "layer", found: "zoom".into() },
            Location::new(5, 5)
        )
    );
}

#[test]
fn a_shot_needs_a_name_once_and_a_length() {
    assert_eq!(
        failure(&format!("{FILM}shot\n")).0,
        StoryboardErrorKind::Missing("the name of the shot")
    );
    assert!(matches!(
        failure(&format!("{FILM}shot a 0s\n")).0,
        StoryboardErrorKind::OutOfRange { .. }
    ));
    let (kind, at) = failure(&format!("{FILM}shot a 1s\nshot a 2s\n"));
    assert_eq!(kind, StoryboardErrorKind::Duplicate { what: "shot", name: "a".into() });
    assert_eq!(at, Location::new(3, 6));
    let (kind, at) = failure(&format!("{FILM}shot a 1s\n    steps hold\n"));
    assert_eq!(
        kind,
        StoryboardErrorKind::UnknownDirective { entry: "shot", found: "steps".into() }
    );
    assert_eq!(at, Location::new(3, 5));
    // A shot may move the film's counter to a corner of its own, or hide
    // it.
    let board = read(&format!(
        "{FILM}    counter bottom-right
shot a 1s
shot b 2s
    counter top-right
shot c 1s
    counter off
"
    ))
    .unwrap();
    assert_eq!(
        board.shots.iter().map(|shot| shot.counter).collect::<Vec<_>>(),
        [ShotCounter::Film, ShotCounter::At(Corner::TopRight), ShotCounter::Off]
    );
    let shown: Vec<Option<Corner>> = (0..3)
        .map(|shot| board.counter_in(ShotIndex(shot)).map(|counter| counter.corner))
        .collect();
    assert_eq!(shown, [Some(Corner::BottomRight), Some(Corner::TopRight), None]);
    assert!(matches!(
        failure(&format!(
            "{FILM}shot a 1s
    counter middle
"
        ))
        .0,
        StoryboardErrorKind::UnknownName(_)
    ));
}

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
fn an_unclosed_quote_is_reported_at_its_line() {
    let source = format!("{FILM}shot a 1s\nlayer a/b\n    source term \"λx. x\n");
    assert_eq!(failure(&source), (StoryboardErrorKind::UnterminatedText, Location::new(4, 17)));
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
fn cameras_go_forwards_in_time_and_stay_within_the_shot() {
    let layer = format!("{FILM}shot a 4s\nlayer a/b\n    source term \"x\"\n");
    let (kind, _) =
        failure(&format!("{layer}    camera at 2s fit whole\n    camera at 1s fit whole\n"));
    assert!(matches!(kind, StoryboardErrorKind::OutOfRange { what: "the time of a camera", .. }));
    let (kind, _) = failure(&format!("{layer}    camera at 5s fit whole\n"));
    assert!(matches!(kind, StoryboardErrorKind::OutOfRange { what: "a time in a shot", .. }));
    let (kind, _) = failure(&format!("{layer}    camera 1s fit whole\n"));
    assert_eq!(kind, StoryboardErrorKind::Expected { expected: "at", found: "1s".into() });
    let (kind, _) = failure(&format!("{layer}    camera at 1s fit whole margin 60%\n"));
    assert!(matches!(kind, StoryboardErrorKind::OutOfRange { what: "a margin", .. }));
    let (kind, _) = failure(&format!("{layer}    camera at 1s fit whole bouncy\n"));
    assert_eq!(kind, StoryboardErrorKind::Unexpected("bouncy".into()));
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
fn palettes_hold_each_name_once_with_a_hue_in_range() {
    let (kind, _) = failure(&format!("{FILM}palette\n    a 10 a 20\nshot s 1s\n"));
    assert_eq!(kind, StoryboardErrorKind::Duplicate { what: "hue", name: "a".into() });
    let (kind, _) = failure(&format!("{FILM}palette\n    a 400\nshot s 1s\n"));
    assert!(matches!(kind, StoryboardErrorKind::OutOfRange { .. }));
    let (kind, _) = failure(&format!("{FILM}palette\n    a\nshot s 1s\n"));
    assert_eq!(kind, StoryboardErrorKind::Missing("a hue"));
    let (kind, _) = failure(&format!("{FILM}palette loud\nshot s 1s\n"));
    assert_eq!(kind, StoryboardErrorKind::Unexpected("loud".into()));
}

#[test]
fn an_indented_line_with_nothing_above_is_a_layout_error() {
    let (kind, at) = failure("    film 1920x1080 60fps\n");
    assert!(matches!(kind, StoryboardErrorKind::Layout(_)));
    assert_eq!(at, Location::new(1, 5));
}

#[test]
fn errors_render_with_their_line() {
    let source = format!("{FILM}shot a one\n");
    let rendered = read(&source).unwrap_err().render(&source);
    assert!(
        rendered.starts_with("2:8: expected a time such as 1.5s or 250ms, found \"one\""),
        "{rendered}"
    );
    assert!(rendered.contains("shot a one"), "{rendered}");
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
        StoryboardErrorKind::Missing("of")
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
fn a_run_is_read_with_its_defaults_and_shown_by_layers() {
    let run =
        "run stories\n    model /models/stories260K.bin\n    tokenizer \"/models/tok 512.bin\"\n";
    let layers =
        "shot a 4s\nlayer a/term\n    source run stories\nlayer a/page\n    source page stories\n";
    let board = read(&format!("{FILM}{run}{layers}")).unwrap();
    let spec = &board.runs[0];
    assert_eq!(spec.name, "stories");
    assert_eq!(spec.model, std::path::PathBuf::from("/models/stories260K.bin"));
    assert_eq!(spec.tokenizer, std::path::PathBuf::from("/models/tok 512.bin"));
    assert_eq!((spec.prompt.as_str(), spec.tokens), ("", 8));
    assert_eq!(spec.window, RunWindow { width: 64, keep: 32 });
    assert_eq!(spec.page, PageCells { columns: 32, rows: 4 });
    assert_eq!(spec.cycles, Cycles::ONE);
    assert_eq!(spec.drawing, None);
    assert_eq!(board.layers[0].source, SourceSpec::Run { run: RunIndex(0), view: RunView::Term });
    assert_eq!(board.layers[1].source, SourceSpec::Run { run: RunIndex(0), view: RunView::Page });

    let given = format!(
        "{FILM}{run}    prompt \"Once upon a time\"\n    tokens 12\n    window 128,64\n    page 24x6\n    cycles 4\n    policy reduce\n    draw 0.8 seed 7\n{layers}"
    );
    let spec = &read(&given).unwrap().runs[0];
    assert_eq!(spec.cycles, Cycles::new(4).unwrap());
    assert_eq!((spec.prompt.as_str(), spec.tokens), ("Once upon a time", 12));
    assert_eq!(spec.window, RunWindow { width: 128, keep: 64 });
    assert_eq!(spec.page, PageCells { columns: 24, rows: 6 });
    assert_eq!(spec.policy, "reduce");
    assert_eq!(spec.drawing, Some(RunDrawing { temperature: 0.8, seed: 7 }));
}

#[test]
fn a_malformed_run_is_refused_where_it_goes_wrong() {
    let run = "run stories\n    model m.bin\n    tokenizer t.bin\n";
    let with = |line: &str| failure(&format!("{FILM}{run}    {line}\nshot a 1s\n"));
    assert_eq!(with("window 64,64").1, Location::new(5, 12));
    assert!(matches!(
        with("window 64,64").0,
        StoryboardErrorKind::OutOfRange { what: "the tokens a window keeps", .. }
    ));
    assert!(matches!(with("window 64").0, StoryboardErrorKind::Expected { .. }));
    assert!(matches!(
        with("tokens 0").0,
        StoryboardErrorKind::OutOfRange { what: "the tokens of a run", .. }
    ));
    assert!(matches!(
        with("page 0x4").0,
        StoryboardErrorKind::OutOfRange { what: "the sides of a page", .. }
    ));
    for cycles in ["0", "17", "5000000000"] {
        assert!(
            matches!(
                with(&format!("cycles {cycles}")).0,
                StoryboardErrorKind::OutOfRange {
                    what: "the cycles across a pixel of a run's display",
                    ..
                }
            ),
            "{cycles}"
        );
    }
    assert_eq!(with("cycles 2.5").1, Location::new(5, 12));
    assert_eq!(
        with("cycles").0,
        StoryboardErrorKind::Missing("the cycles across a pixel of the display")
    );
    assert_eq!(
        with("cycles 2\n    cycles 3"),
        (StoryboardErrorKind::Repeated("cycles"), Location::new(6, 5))
    );
    assert!(matches!(with("policy sometimes").0, StoryboardErrorKind::Unexpected(_)));
    assert!(matches!(
        with("draw 0").0,
        StoryboardErrorKind::OutOfRange { what: "a temperature", .. }
    ));
    assert!(matches!(with("prompt once").0, StoryboardErrorKind::Expected { .. }));
    assert_eq!(with("model n.bin"), (StoryboardErrorKind::Repeated("model"), Location::new(5, 5)));
    assert!(matches!(with("weights w.bin").0, StoryboardErrorKind::UnknownDirective { .. }));
    assert_eq!(
        failure(&format!("{FILM}run stories\n    model m.bin\nshot a 1s\n")).0,
        StoryboardErrorKind::Required("tokenizer")
    );
    assert!(matches!(
        failure(&format!("{FILM}{run}{run}shot a 1s\n")).0,
        StoryboardErrorKind::Duplicate { what: "run", .. }
    ));
    let layer = "shot a 1s\nlayer a/b\n    source run elsewhere\n";
    assert_eq!(
        failure(&format!("{FILM}{run}{layer}")).0,
        StoryboardErrorKind::Undefined { what: "run", name: "elsewhere".into() }
    );
    let engine = "shot a 1s\nlayer a/b\n    source run stories\n    engine machine\n";
    assert!(matches!(
        failure(&format!("{FILM}{run}{engine}")).0,
        StoryboardErrorKind::Unexpected(_)
    ));
}

#[test]
fn a_page_s_display_is_stretched_and_turned_where_a_camera_on_the_run_s_term_finds_it() {
    let run = "run stories\n    model m.bin\n    tokenizer t.bin\n";
    let shot = "shot a 4s\n";
    let term = "layer a/term\n    source run stories\n";
    let page = "layer a/page\n    source page stories\n";
    let board = read(&format!(
        "{FILM}{run}{shot}{term}    camera at 1s fit display actual over 0.5s\n\
         {page}    camera at 0s fit whole actual\n    camera at 1s fit whole top 50% margin 4%\n    stretch at 2s over 1.5s linear\n    \
         turn hue 120 at 2.5s over 0.5s back at 3s over 1s smoother\n"
    ))
    .unwrap();
    assert_eq!(board.layers[0].cameras[0].target, CameraTarget::Display);
    assert_eq!(board.layers[0].cameras[0].fit, Fit::Actual);
    assert_eq!(board.layers[1].cameras[1].fit, Fit::Top(0.5));
    assert_eq!((board.layers[0].stretch, board.layers[0].turn), (None, None));
    let time = |seconds: f64| Seconds::new(seconds).unwrap();
    assert_eq!(
        board.layers[1].stretch,
        Some(Stretch { at: time(2.0), over: time(1.5), easing: Easing::Linear })
    );
    let green = Rgb::of_hue(crate::colour::Hue::new(120.0).unwrap());
    assert_eq!(
        board.layers[1].turn,
        Some(Turn {
            colour: green,
            at: time(2.5),
            over: time(0.5),
            back: Some((time(3.0), time(1.0))),
            easing: Easing::Smoother,
        })
    );
    // A stretch and a turn go on the film's easing unless they say
    // otherwise, and a turn need not turn back.
    let board = read(&format!(
        "{FILM}{run}{shot}{page}    stretch at 2s over 1s\n    turn #00ff00 at 1s over 1s\n"
    ))
    .unwrap();
    let easing = board.film.tempo.easing;
    assert_eq!(board.layers[0].stretch.map(|stretch| stretch.easing), Some(easing));
    assert_eq!(board.layers[0].turn.map(|turn| (turn.back, turn.easing)), Some((None, easing)));
    // Malformed: twice, without their times, past the shot, turning back
    // before it has turned, or of what is not a page; a display looked for
    // where there is none.
    let with = |layer: &str, line: &str| failure(&format!("{FILM}{run}{shot}{layer}    {line}\n"));
    assert_eq!(
        with(page, "stretch at 1s over 1s\n    stretch at 2s over 1s").0,
        StoryboardErrorKind::Repeated("stretch")
    );
    assert_eq!(
        with(page, "turn hue 1 at 1s over 1s\n    turn hue 2 at 2s over 1s").0,
        StoryboardErrorKind::Repeated("turn")
    );
    assert_eq!(with(page, "stretch 1s").0, StoryboardErrorKind::Missing("at"));
    assert_eq!(with(page, "stretch at 1s").0, StoryboardErrorKind::Missing("over"));
    assert_eq!(with(page, "turn hue 120 at 1s").0, StoryboardErrorKind::Missing("over"));
    assert_eq!(
        with(page, "turn hue 120 at 1s over 1s back 3s over 1s").0,
        StoryboardErrorKind::Missing("at")
    );
    assert!(matches!(
        with(page, "stretch at 5s over 1s").0,
        StoryboardErrorKind::OutOfRange { .. }
    ));
    assert!(matches!(
        with(page, "turn hue 120 at 1s over 1s back at 5s over 1s").0,
        StoryboardErrorKind::OutOfRange { .. }
    ));
    let (kind, at) = with(page, "turn hue 120 at 1s over 1s back at 1.5s over 1s");
    assert!(matches!(
        kind,
        StoryboardErrorKind::OutOfRange { what: "when the display turns back", .. }
    ));
    assert_eq!(at, Location::new(8, 40));
    for line in ["stretch at 1s over 1s", "turn hue 120 at 1s over 1s"] {
        let (kind, at) = with(term, line);
        assert!(matches!(kind, StoryboardErrorKind::Unexpected(_)), "{line}");
        assert_eq!(at, Location::new(8, 5));
    }
    let (kind, at) = with(page, "camera at 0s fit display");
    assert!(matches!(kind, StoryboardErrorKind::Unexpected(_)));
    assert_eq!(at, Location::new(8, 5));
    let term_of_text = "layer a/text\n    source term \"x\"\n";
    assert!(matches!(
        with(term_of_text, "camera at 0s fit display").0,
        StoryboardErrorKind::Unexpected(_)
    ));
    // A card's term that becomes an interleaved display is averaged, and
    // then stretched; nothing else is averaged, and a card's display is
    // not stretched unless it is averaged.
    let card = "layer a/card\n    source exhibit display-draw\n";
    let board = read(&format!(
        "{FILM}{run}{shot}{card}    average at 1s over 0.5s linear\n    stretch at 2s over 1s\n"
    ))
    .unwrap();
    assert_eq!(
        board.layers[0].average,
        Some(Average { at: time(1.0), over: time(0.5), easing: Easing::Linear })
    );
    assert_eq!(board.layers[0].stretch.map(|stretch| stretch.at), Some(time(2.0)));
    assert_eq!(
        with(card, "average at 1s over 1s\n    average at 2s over 1s").0,
        StoryboardErrorKind::Repeated("average")
    );
    assert_eq!(with(card, "average at 1s").0, StoryboardErrorKind::Missing("over"));
    let ring = "layer a/card\n    source exhibit display-ring\n";
    for (layer, line) in [
        (page, "average at 1s over 1s"),
        (term, "average at 1s over 1s"),
        (ring, "average at 1s over 1s"),
        (card, "stretch at 1s over 1s"),
    ] {
        let (kind, at) = with(layer, line);
        assert!(matches!(kind, StoryboardErrorKind::Unexpected(_)), "{line}");
        assert_eq!(at, Location::new(8, 5));
    }
    // A page shows what it writes new in a colour that fades; nothing
    // else writes text.
    let board = read(&format!("{FILM}{run}{shot}{page}    new hue 120 fade 1.5s\n")).unwrap();
    let green = Rgb::of_hue(crate::colour::Hue::new(120.0).unwrap());
    assert_eq!(
        board.layers[0].newest,
        Some(Newest { colour: green, fades: Seconds::new(1.5).unwrap() })
    );
    assert_eq!(with(page, "new hue 120").0, StoryboardErrorKind::Missing("fade"));
    assert_eq!(
        with(page, "new hue 120 fade 1s\n    new hue 120 fade 1s").0,
        StoryboardErrorKind::Repeated("new")
    );
    let (kind, at) = with(term, "new hue 120 fade 1s");
    assert!(matches!(kind, StoryboardErrorKind::Unexpected(_)));
    assert_eq!(at, Location::new(8, 5));
}

#[test]
fn a_page_stands_on_its_display_alone_if_it_says_so_and_on_its_frame_otherwise() {
    let run = "run stories\n    model m.bin\n    tokenizer t.bin\n";
    let shot = "shot a 4s\n";
    let page = "layer a/page\n    source page stories\n    border #ffffff\n";
    let term = "layer a/term\n    source run stories\n";
    let board = read(&format!(
        "{FILM}{run}{shot}{page}    ground display\n{term}    place inset top-left 30%\n    \
         ground frame\nlayer a/plain\n    source term \"x\"\n"
    ))
    .unwrap();
    let grounds: Vec<Ground> = board.layers.iter().map(|layer| layer.ground).collect();
    assert_eq!(grounds, [Ground::Display, Ground::Frame, Ground::Frame]);
    assert_eq!(Ground::ALL.map(Ground::name), ["frame", "display"]);
    // Malformed: twice, without what, with a word of no ground, with a
    // word after it, or on its display what shows no display in blocks.
    let with = |layer: &str, line: &str| failure(&format!("{FILM}{run}{shot}{layer}    {line}\n"));
    assert_eq!(
        with(page, "ground display\n    ground frame").0,
        StoryboardErrorKind::Repeated("ground")
    );
    assert_eq!(with(page, "ground").0, StoryboardErrorKind::Missing("what the layer stands on"));
    assert!(matches!(with(page, "ground blocks").0, StoryboardErrorKind::UnknownName(_)));
    assert!(matches!(with(page, "ground display now").0, StoryboardErrorKind::Unexpected(_)));
    let (kind, at) = with(term, "ground display");
    assert!(matches!(kind, StoryboardErrorKind::Unexpected(_)));
    assert_eq!(at, Location::new(8, 5));
}

#[test]
fn a_display_in_blocks_rises_to_full_contrast_once_it_is_stretched() {
    let run = "run stories\n    model m.bin\n    tokenizer t.bin\n";
    let shot = "shot a 4s\n";
    let page = "layer a/page\n    source page stories\n";
    let time = |seconds: f64| Seconds::new(seconds).unwrap();
    let board = read(&format!(
        "{FILM}{run}{shot}{page}    stretch at 1s over 1s\n    contrast at 2.5s over 1s linear\n"
    ))
    .unwrap();
    assert_eq!(
        board.layers[0].contrast,
        Some(Contrast { at: time(2.5), over: time(1.0), easing: Easing::Linear })
    );
    // On the film's easing unless it says otherwise; at any time on a
    // display not stretched; and on a card's display once averaged.
    let board = read(&format!("{FILM}{run}{shot}{page}    contrast at 0.5s over 1s\n")).unwrap();
    let easing = board.film.tempo.easing;
    assert_eq!(board.layers[0].contrast.map(|contrast| contrast.easing), Some(easing));
    let card = "layer a/card\n    source exhibit display-draw\n";
    let board = read(&format!(
        "{FILM}{run}{shot}{card}    average at 1s over 0.5s\n    contrast at 2s over 1s\n"
    ))
    .unwrap();
    assert_eq!(board.layers[0].contrast.map(|contrast| contrast.at), Some(time(2.0)));
    // Malformed: twice, without its times, past the shot, before the
    // stretch is done, or of what shows no display in blocks.
    let with = |layer: &str, line: &str| failure(&format!("{FILM}{run}{shot}{layer}    {line}\n"));
    assert_eq!(
        with(page, "contrast at 1s over 1s\n    contrast at 2s over 1s").0,
        StoryboardErrorKind::Repeated("contrast")
    );
    assert_eq!(with(page, "contrast 1s").0, StoryboardErrorKind::Missing("at"));
    assert_eq!(with(page, "contrast at 1s").0, StoryboardErrorKind::Missing("over"));
    assert!(matches!(
        with(page, "contrast at 5s over 1s").0,
        StoryboardErrorKind::OutOfRange { .. }
    ));
    let (kind, at) = with(page, "stretch at 1s over 1s\n    contrast at 1.5s over 1s");
    assert!(matches!(
        kind,
        StoryboardErrorKind::OutOfRange { what: "when a display rises to full contrast", .. }
    ));
    assert_eq!(at, Location::new(9, 17));
    let term = "layer a/term\n    source run stories\n";
    for layer in [term, card] {
        let (kind, at) = with(layer, "contrast at 1s over 1s");
        assert!(matches!(kind, StoryboardErrorKind::Unexpected(_)), "{layer}");
        assert_eq!(at, Location::new(8, 5));
    }
}

#[test]
fn a_shot_fades_out_to_black_from_a_time_to_its_end() {
    let board =
        read(&format!("{FILM}shot a 4s\n    fade out at 2.5s linear\nshot b 1s\n")).unwrap();
    let at = Seconds::new(2.5).unwrap();
    assert_eq!(board.shots[0].fade_out, Some(FadeOut { at, easing: Easing::Linear }));
    assert_eq!(board.shots[1].fade_out, None);
    // On the film's easing unless it says otherwise.
    let board = read(&format!("{FILM}shot a 4s\n    fade out at 1s\n")).unwrap();
    let easing = board.film.tempo.easing;
    assert_eq!(board.shots[0].fade_out.map(|fade| fade.easing), Some(easing));
    // Malformed: without its words, twice, or at or past its end.
    let with = |line: &str| failure(&format!("{FILM}shot a 4s\n    {line}\n"));
    assert_eq!(with("fade at 1s").0, StoryboardErrorKind::Missing("out"));
    assert_eq!(with("fade out 1s").0, StoryboardErrorKind::Missing("at"));
    assert_eq!(with("fade out at 1s\n    fade out at 2s").0, StoryboardErrorKind::Repeated("fade"));
    let (kind, at) = with("fade out at 4s");
    assert!(matches!(kind, StoryboardErrorKind::OutOfRange { what: "when a shot fades out", .. }));
    assert_eq!(at, Location::new(3, 17));
}

#[test]
fn a_camera_looks_at_an_area_of_its_target_given_by_four_sides() {
    let layer = "shot a 1s\nlayer a/b\n    source term \"x\"\n";
    let board =
        read(&format!("{FILM}{layer}    camera at 0s fit whole area 10,-2.5,330,200 keep\n"))
            .unwrap();
    let area = PictureBox { left: 10.0, top: -2.5, right: 330.0, bottom: 200.0 };
    assert_eq!(board.layers[0].cameras[0].area, Some(area));
    assert_eq!(board.layers[0].cameras[0].fit, Fit::Keep);
    assert_eq!(read(&format!("{FILM}{layer}")).unwrap().layers[0].cameras[0].area, None);
    for written in ["10,20,330", "a,b,c,d", "1,2,3,4,5", "1,2,3,inf"] {
        let (kind, at) =
            failure(&format!("{FILM}{layer}    camera at 0s fit whole area {written}\n"));
        assert!(matches!(kind, StoryboardErrorKind::Expected { .. }), "{written}: {kind:?}");
        assert_eq!(at, Location::new(5, 33), "{written}");
    }
    for written in ["10,20,10,40", "10,20,30,20", "10,20,5,40"] {
        let (kind, _) =
            failure(&format!("{FILM}{layer}    camera at 0s fit whole area {written}\n"));
        assert!(matches!(kind, StoryboardErrorKind::OutOfRange { .. }), "{written}: {kind:?}");
    }
    let (kind, _) = failure(&format!("{FILM}{layer}    camera at 0s fit whole area\n"));
    assert!(matches!(kind, StoryboardErrorKind::Missing(_)), "{kind:?}");
}

#[test]
fn a_camera_settles_on_a_run_s_term_only() {
    let run = "run stories\n    model m.bin\n    tokenizer t.bin\n";
    let layer = "shot a 1s\nlayer a/b\n    source run stories\n";
    let settled = read(&format!("{FILM}{run}{layer}    settle 0.9s\n")).unwrap();
    assert_eq!(settled.layers[0].settle, Seconds::new(0.9).unwrap());
    assert_eq!(read(&format!("{FILM}{run}{layer}")).unwrap().layers[0].settle, Seconds::ZERO);
    // Not on a term an engine reduces, nor on a run's page.
    for source in ["term \"(λx. x) (λy. y)\"", "page stories"] {
        let text = format!("{FILM}{run}shot a 1s\nlayer a/b\n    source {source}\n    settle 1s\n");
        let (kind, at) = failure(&text);
        assert!(matches!(kind, StoryboardErrorKind::Unexpected(_)), "{source}");
        assert_eq!(at, Location::new(8, 12), "{source}");
    }
    // A time it must be.
    let (kind, _) = failure(&format!("{FILM}{run}{layer}    settle soon\n"));
    assert!(!matches!(kind, StoryboardErrorKind::Unexpected(_)), "{kind:?}");
    let (kind, _) = failure(&format!("{FILM}{run}{layer}    settle\n"));
    assert!(!matches!(kind, StoryboardErrorKind::Unexpected(_)), "{kind:?}");
}

#[test]
fn a_run_s_term_takes_colours_for_its_regions_and_a_tone() {
    let run = "run stories\n    model m.bin\n    tokenizer t.bin\n";
    let layer = "shot a 1s\nlayer a/b\n    source run stories\n";
    let board = read(&format!(
        "{FILM}{run}{layer}    region attention hue 230\n    region page #ff00ff\n    tone gamma 0.5\n    place inset bottom-left 30% by 9%\n    border #ffffff\n"
    ))
    .unwrap();
    let layer_read = &board.layers[0];
    assert_eq!(layer_read.border, Some(Rgb::WHITE));
    assert_eq!(read(&format!("{FILM}{run}{layer}")).unwrap().layers[0].border, None);
    let hue = |degrees| Rgb::of_hue(crate::colour::Hue::new(degrees).unwrap());
    assert_eq!(
        layer_read.regions,
        vec![(RunRegion::Attention, hue(230.0)), (RunRegion::Page, Rgb::from_srgb8(255, 0, 255))]
    );
    assert_eq!(layer_read.tone, Tone::gamma(0.5).unwrap());
    assert_eq!(
        layer_read.place,
        Place::Inset { corner: Corner::BottomLeft, fraction: 0.3, height: Some(0.09) }
    );
    assert_eq!(read(&format!("{FILM}{run}{layer}")).unwrap().layers[0].tone, Tone::LINEAR);
    // Its regions turn white when it says, or never.
    let white = read(&format!(
        "{FILM}{run}{layer}    whiten at 0.5s
"
    ))
    .unwrap();
    assert_eq!(white.layers[0].whitens, Some(Seconds::new(0.5).unwrap()));
    assert_eq!(layer_read.whitens, None);
    // Malformed: an unknown region, one given twice, regions of what is not
    // a run's term, tones out of range or repeated, whitening repeated, with
    // no time or after the shot.
    let with = |line: &str| failure(&format!("{FILM}{run}{layer}    {line}\n")).0;
    assert!(matches!(with("region heads hue 30"), StoryboardErrorKind::UnknownName(_)));
    assert!(matches!(
        with("region mlp hue 30\n    region mlp hue 40"),
        StoryboardErrorKind::Duplicate { what: "region", .. }
    ));
    assert!(matches!(
        failure(&format!(
            "{FILM}shot a 1s\nlayer a/b\n    source term \"x\"\n    region mlp hue 30\n"
        ))
        .0,
        StoryboardErrorKind::Unexpected(_)
    ));
    assert!(matches!(with("tone gamma 0"), StoryboardErrorKind::Expected { .. }));
    assert!(matches!(with("tone gamma 5"), StoryboardErrorKind::Expected { .. }));
    assert!(matches!(with("tone loud"), StoryboardErrorKind::UnknownDirective { .. }));
    assert_eq!(with("tone linear\n    tone linear"), StoryboardErrorKind::Repeated("tone"));
    assert_eq!(with("whiten at 0s\n    whiten at 0.5s"), StoryboardErrorKind::Repeated("whiten"));
    assert_eq!(with("whiten 0.5s"), StoryboardErrorKind::Missing("at"));
    assert!(matches!(with("whiten at 2s"), StoryboardErrorKind::OutOfRange { .. }));
    assert!(matches!(
        with("place inset top-left 30% by 0%"),
        StoryboardErrorKind::OutOfRange { what: "the height of an inset", .. }
    ));
    let camera =
        read(&format!("{FILM}{run}{layer}    camera at 0s fit regions squeeze 100x\n")).unwrap();
    assert_eq!(camera.layers[0].cameras[0].target, CameraTarget::Regions(Vec::new()));
    let caption =
        read(&format!("{FILM}{run}{layer}    caption 0s..1s \"attention\" on attention\n"))
            .unwrap();
    assert_eq!(caption.layers[0].captions[0].on, Some(RunRegion::Attention));
    let across = read(&format!("{FILM}{run}{layer}    caption 0s..1s \"a\" bottom\n")).unwrap();
    assert_eq!(across.layers[0].captions[0].on, None);
    assert_eq!(across.layers[0].captions[0].position, CaptionPosition::Bottom);
    assert!(read(&format!("{FILM}{run}{layer}    caption 0s..1s \"a\" on heads\n")).is_err());
    assert!(read(&format!("{FILM}{run}{layer}    caption 0s..1s \"a\" on\n")).is_err());
    let camera =
        read(&format!("{FILM}{run}{layer}    camera at 0s fit regions mlp,embedding keep\n"))
            .unwrap();
    assert_eq!(
        camera.layers[0].cameras[0].target,
        CameraTarget::Regions(vec![RunRegion::Mlp, RunRegion::Embedding])
    );
    assert_eq!(Tone::gamma(0.5).unwrap().light(0.25), 0.5);
    assert_eq!(Tone::LINEAR.light(0.25), 0.25);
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
    assert_eq!(with("    beat 2s 0\n").0, StoryboardErrorKind::Missing("at"));
    // An exponential pace takes the time of its first step and the time
    // its rate doubles in, both more than none.
    assert_eq!(with("    beat 2s at all exp double 1s\n").0, StoryboardErrorKind::Missing("first"));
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
        StoryboardErrorKind::Missing("at")
    ));
    assert!(matches!(
        with("fly at 0.5s 2s to a/whole attention"),
        StoryboardErrorKind::Missing("over")
    ));
    assert!(matches!(
        with("fly at 0.5s over 2s a/whole attention"),
        StoryboardErrorKind::Missing("to")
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
fn a_card_says_its_example_in_parts_that_stand_for_parts_of_its_term() {
    let card = "shot a 12s\nlayer a/card\n    source term \"(λx. x) (λy. y)\"\n";
    let lines = "    title   \"identity\" at 0s
    example at 0.5s spread 1s rise 2s gather 5s white 6s
    say     \"id\" function hue 330
    say     \"y\" argument 1 #ff8800
    result  \"y\" hue 120 at 8s land 9.5s
    move    at 8s to cell 1,2 of 3x2
    move    at 10s over 0.5s to full
";
    let board = read(&format!("{FILM}{card}{lines}")).unwrap();
    let layer = &board.layers[0];
    let card = layer.card.as_ref().expect("a card");
    assert_eq!(card.title, Some(("identity".into(), Seconds::ZERO)));
    let beats = card.example.expect("an example");
    assert_eq!(
        [beats.appears, beats.spreads, beats.rises, beats.gathers, beats.whitens].map(Seconds::get),
        [0.5, 1.0, 2.0, 5.0, 6.0]
    );
    assert_eq!(
        card.said.iter().map(|said| (said.text.as_str(), said.stands_for)).collect::<Vec<_>>(),
        [("id", StandsFor::Function), ("y", StandsFor::Argument(1))]
    );
    assert_eq!(card.said[1].colour, Rgb::from_srgb8(0xff, 0x88, 0x00));
    assert_eq!(
        card.result.as_ref().map(|result| (
            result.text.as_str(),
            result.turns.get(),
            result.lands.get()
        )),
        Some(("y", 8.0, 9.5))
    );
    assert_eq!(card.result.as_ref().and_then(|result| result.unfolds), None);
    // A move takes the tempo's long time unless it says.
    assert_eq!(layer.moves.len(), 2);
    assert_eq!(layer.moves[0].over, board.film.tempo.long);
    assert_eq!(layer.moves[0].to, Place::Cell { column: 0, row: 1, columns: 3, rows: 2 });
    assert_eq!((layer.moves[1].over.get(), layer.moves[1].to), (0.5, Place::Full));
    // A layer with none of it is no card.
    assert_eq!(
        read(&format!("{FILM}shot a 1s\nlayer a/b\n    source term \"x\"\n")).unwrap().layers[0]
            .card,
        None
    );
    // Malformed: words with no example, an example with no words, a part
    // given twice, a colour that is not one, a move back in time, a beat
    // of an example before the one before it, a beat left out, a result
    // that lands before it turns, a note with no example.
    let with = |text: &str| {
        failure(&format!("{FILM}shot a 12s\nlayer a/card\n    source term \"x\"\n{text}")).0
    };
    assert!(matches!(with("    say \"x\" function hue 3\n"), StoryboardErrorKind::Unexpected(_)));
    assert!(matches!(
        with("    example at 0s spread 1s rise 2s gather 6s white 7.5s\n"),
        StoryboardErrorKind::Unexpected(_)
    ));
    assert!(matches!(
        with(
            "    example at 0s spread 1s rise 2s gather 6s white 7.5s\n    say \"a\" function hue 3\n    say \"b\" function hue 4\n"
        ),
        StoryboardErrorKind::Repeated("function")
    ));
    assert!(matches!(
        with(
            "    example at 0s spread 1s rise 2s gather 6s white 7.5s\n    say \"a\" argument 1 hue 3\n    say \"b\" argument 1 hue 4\n"
        ),
        StoryboardErrorKind::Repeated("argument")
    ));
    assert!(matches!(
        with(
            "    example at 0s spread 1s rise 2s gather 6s white 7.5s\n    say \"a\" argument 0 hue 3\n"
        ),
        StoryboardErrorKind::OutOfRange { .. }
    ));
    assert!(matches!(
        with(
            "    example at 0s spread 1s rise 2s gather 6s white 7.5s\n    say \"a\" function red\n"
        ),
        StoryboardErrorKind::Expected { .. }
    ));
    assert!(matches!(
        with("    move at 2s to full\n    move at 1s to full\n"),
        StoryboardErrorKind::OutOfRange { .. }
    ));
    assert!(matches!(
        with("    example at 2s spread 1s rise 3s gather 6s white 7s\n"),
        StoryboardErrorKind::OutOfRange { .. }
    ));
    assert!(matches!(
        with("    example at 0s spread 1s rise 2s white 7s\n"),
        StoryboardErrorKind::Missing("gather")
    ));
    assert!(matches!(
        with("    example at 0s become 1s\n"),
        StoryboardErrorKind::Missing("spread")
    ));
    assert!(matches!(
        with(&format!(
            "    {}\n    say \"a\" function hue 3\n    result \"b\" hue 3 at 9s land 8s\n",
            "example at 0s spread 1s rise 2s gather 6s white 7.5s"
        )),
        StoryboardErrorKind::OutOfRange { .. }
    ));
    assert!(matches!(
        with(&format!(
            "    {}\n    say \"a\" function hue 3\n    result \"b\" hue 3 at 9s\n",
            "example at 0s spread 1s rise 2s gather 6s white 7.5s"
        )),
        StoryboardErrorKind::Missing("land")
    ));
    assert!(matches!(with("    move at 2s full\n"), StoryboardErrorKind::Missing("to")));
    assert!(matches!(
        with("    title \"a\" at 1s\n    title \"b\" at 2s\n"),
        StoryboardErrorKind::Repeated("title")
    ));
}

#[test]
fn a_film_moves_everything_at_one_tempo() {
    assert_eq!(read(GOOD).unwrap().film.tempo, Tempo::DEFAULT);
    let film = |tempo: &str| {
        format!(
            "film 1920x1080 60fps\n    tempo {tempo}\nshot a 1s\nlayer a/b\n    source term \"x\"\n"
        )
    };
    let tempo = read(&film("linear 0.25s 2s")).unwrap().film.tempo;
    assert_eq!((tempo.easing, tempo.short.get(), tempo.long.get()), (Easing::Linear, 0.25, 2.0));
    assert!(matches!(failure(&film("linear 0s 2s")).0, StoryboardErrorKind::OutOfRange { .. }));
    assert!(matches!(failure(&film("linear 1s")).0, StoryboardErrorKind::Missing(_)));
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
        StoryboardErrorKind::Missing("ratio")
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
fn every_storyboard_of_the_crate_reads() {
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("storyboards");
    let mut read_any = false;
    for entry in std::fs::read_dir(&directory).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|extension| extension == "film") {
            let text = std::fs::read_to_string(&path).unwrap();
            if let Err(error) = read(&text) {
                panic!("{}: {}", path.display(), error.render(&text));
            }
            read_any = true;
        }
    }
    assert!(read_any);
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

#[test]
fn every_easing_a_storyboard_does_not_name_is_its_film_s() {
    // A film whose tempo is a smootherstep: its beats, cameras, flights,
    // stretches, turns and steps that fill their time go on it.
    // Its beats, cameras, fades, flights, stretches, turns and steps that
    // fill their time or ramp go on it.
    for (film, easing) in [
        ("film 320x180 30fps\n    tempo smoother 0.5s 1.2s\n", Easing::Smoother),
        ("film 320x180 30fps\n    tempo ease-in 0.5s 1.2s\n", Easing::EaseIn),
        // And a film that names no tempo eases on a smootherstep.
        ("film 320x180 30fps\n", Easing::Smoother),
    ] {
        let board = read(&format!(
            "{film}shot a 10s\nlayer a/one\n    source term \"(λx. x) (λy. y)\"\n    \
             beat 1s at 0\n    beat 2s at all\n    camera at 0s fit whole\n    \
             camera at 1s fit whole over 1s\n    fade 0.5s\n\
             layer a/two\n    source term \"(λx. x) (λy. y)\"\n    steps fill\n\
             layer a/three\n    source term \"(λx. x) (λy. y)\"\n    steps ramp 1 2\n"
        ))
        .unwrap();
        let one = &board.layers[0];
        assert_eq!(one.beats[1].pace, Pace::Eased(easing));
        assert!(one.cameras.iter().all(|key| key.easing == easing));
        assert_eq!(one.fade.easing, easing);
        let StepsSpec::Fill { easing: filled, .. } = board.layers[1].steps else { panic!("fills") };
        assert_eq!(filled, easing);
        assert_eq!(board.layers[1].cameras[0].easing, easing);
        let StepsSpec::Ramp { easing: ramped, .. } = board.layers[2].steps else { panic!("ramps") };
        assert_eq!(ramped, easing);
    }
    // No storyboard of the crate's, the film's own among them, names any
    // other easing for anything it eases.
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("storyboards");
    let mut read_boards = 0;
    for entry in std::fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|extension| extension != "film") {
            continue;
        }
        let board = read(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let named = path.display();
        read_boards += 1;
        let mut easings = vec![board.film.tempo.easing];
        for layer in &board.layers {
            easings.extend(layer.beats.iter().filter_map(|beat| match beat.pace {
                Pace::Eased(easing) => Some(easing),
                Pace::Exponential { .. } => None,
            }));
            easings.extend(layer.cameras.iter().map(|key| key.easing));
            easings.push(layer.fade.easing);
            if let StepStyle::Move(motion) = layer.style {
                easings.push(motion.easing);
            }
            match layer.steps {
                StepsSpec::Ramp { easing, .. } | StepsSpec::Fill { easing, .. } => {
                    easings.push(easing);
                }
                StepsSpec::Each(_) | StepsSpec::PerFrame(_) | StepsSpec::Hold => {}
            }
            easings.extend(layer.fly.map(|flight| flight.easing));
            easings.extend(layer.average.map(|average| average.easing));
            easings.extend(layer.stretch.map(|stretch| stretch.easing));
            easings.extend(layer.turn.map(|turn| turn.easing));
        }
        assert!(easings.iter().all(|&easing| easing == Easing::Smoother), "{named}: {easings:?}");
    }
    assert!(read_boards >= 4);
}

#[test]
fn the_result_of_an_exhibit_that_draws_a_display_unfolds_into_its_screen() {
    let layer = |source: &str, result: &str| {
        format!(
            "{FILM}shot a 20s\nlayer a/card\n    source {source}\n    engine stepper\n    {}\n    {}\n    {result}\n",
            "example at 0s spread 1s rise 2s gather 6s white 7s", "say \"draw\" function hue 3"
        )
    };
    let ring = "exhibit display-ring-deep";
    let board = read(&layer(ring, "result \"#X\" hue 120 at 9s unfold 10s land 12s")).unwrap();
    let result = board.layers[0].card.as_ref().and_then(|card| card.result.clone()).unwrap();
    assert_eq!(result.unfolds, Some(Seconds::new(10.0).unwrap()));
    // It unfolds once it has turned, and lands once it has unfolded.
    for (times, what) in [
        ("at 9s unfold 8s land 12s", "when the result unfolds"),
        ("at 9s unfold 11s land 10s", "when the result lands"),
    ] {
        let (kind, _) = failure(&layer(ring, &format!("result \"#X\" hue 120 {times}")));
        assert!(
            matches!(kind, StoryboardErrorKind::OutOfRange { what: found, .. } if found == what),
            "{times}"
        );
    }
    // Only an exhibit that draws a display has a screen to unfold into.
    for source in ["exhibit not-true", "term \"(λx. x) (λy. y)\""] {
        let (kind, at) = failure(&layer(source, "result \"y\" hue 120 at 9s unfold 10s land 12s"));
        assert!(matches!(kind, StoryboardErrorKind::Unexpected(_)), "{source}");
        // At the time it would unfold at.
        assert_eq!(at, Location::new(8, 37), "{source}");
    }
}

#[test]
fn a_card_replays_from_its_example_to_its_first_move() {
    let card = "shot a 40s\nlayer a/card\n    source term \"(λx. x) (λy. y)\"\n";
    let lines = "    title   \"identity\" at 0s
    example at 0.5s spread 1s rise 2s gather 5s white 6s
    say     \"id\" function hue 330
    say     \"y\" argument 1 hue 200
    move    at 12s to cell 1,2 of 3x2
    move    at 20s to full
";
    let with = |replay: &str| format!("{FILM}{card}{lines}{replay}");
    let board = read(&with("    replay  at 13.5s\n")).unwrap();
    let replay = board.layers[0].card.as_ref().and_then(|card| card.replay);
    let at = |seconds| Seconds::new(seconds).unwrap();
    assert_eq!(replay, Some(Replay { at: at(13.5), from: at(0.5), to: at(12.0) }));
    assert_eq!(read(&with("")).unwrap().layers[0].card.as_ref().unwrap().replay, None);
    // Malformed: repeated, without its time, before its first move, past
    // the shot, and on a card with no example or no move.
    assert_eq!(
        failure(&with("    replay at 13s\n    replay at 14s\n")).0,
        StoryboardErrorKind::Repeated("replay")
    );
    assert_eq!(failure(&with("    replay 13s\n")).0, StoryboardErrorKind::Missing("at"));
    let (kind, location) = failure(&with("    replay at 11s\n"));
    assert!(matches!(kind, StoryboardErrorKind::OutOfRange { .. }), "{kind:?}");
    assert_eq!(location, Location::new(11, 15));
    assert!(matches!(
        failure(&with("    replay at 41s\n")).0,
        StoryboardErrorKind::OutOfRange { .. }
    ));
    let unmoved =
        format!("{FILM}{card}{}    replay at 13s\n", &lines[..lines.find("    move").unwrap()]);
    let (kind, location) = failure(&unmoved);
    assert!(
        matches!(&kind, StoryboardErrorKind::Unexpected(what) if what.starts_with("replay")),
        "{kind:?}"
    );
    assert_eq!(location, Location::new(9, 15));
    let untold =
        format!("{FILM}{card}    title \"a\" at 0s\n    move at 1s to full\n    replay at 2s\n");
    assert!(matches!(failure(&untold).0, StoryboardErrorKind::Unexpected(_)));
}

#[test]
fn a_card_shows_a_term_or_an_exhibit_reduced_by_the_stepper() {
    let card = |source: &str| {
        format!("{FILM}shot a 12s\nlayer a/card\n    source {source}\n    title \"a\" at 0s\n")
    };
    assert!(read(&card("term \"λx. x\"")).is_ok());
    assert!(read(&card("exhibit not-true\n    engine stepper")).is_ok());
    for source in ["exhibit not-true", "term \"λx. x\"\n    engine machine"] {
        let (kind, at) = failure(&card(source));
        assert!(
            matches!(&kind, StoryboardErrorKind::Unexpected(what) if what.starts_with("engine")),
            "{source}: {kind:?}"
        );
        assert_eq!(at, Location::new(3, 1), "{source}");
    }
}
