//! The tests of reading a storyboard: the whole of one, the errors any
//! entry can make, and every storyboard the crate keeps; each kind of
//! entry's own in a file of its own.

mod camera;
mod card;
mod film;
mod layer;
mod run;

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
fn an_unclosed_quote_is_reported_at_its_line() {
    let source = format!("{FILM}shot a 1s\nlayer a/b\n    source term \"λx. x\n");
    assert_eq!(failure(&source), (StoryboardErrorKind::UnterminatedText, Location::new(4, 17)));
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
