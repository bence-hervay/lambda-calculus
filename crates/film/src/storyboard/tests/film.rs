//! Reading the film, its shots and its palette.

use super::*;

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
    assert_eq!(
        with("fade at 1s").0,
        StoryboardErrorKind::Expected { expected: "out", found: "at".into() }
    );
    assert_eq!(
        with("fade out 1s").0,
        StoryboardErrorKind::Expected { expected: "at", found: "1s".into() }
    );
    assert_eq!(with("fade out at 1s\n    fade out at 2s").0, StoryboardErrorKind::Repeated("fade"));
    let (kind, at) = with("fade out at 4s");
    assert!(matches!(kind, StoryboardErrorKind::OutOfRange { what: "when a shot fades out", .. }));
    assert_eq!(at, Location::new(3, 17));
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
