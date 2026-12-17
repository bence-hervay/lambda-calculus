//! Reading a card: its title, example, words and result, and its replay.

use super::*;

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
        StoryboardErrorKind::Expected { expected: "gather", .. }
    ));
    assert!(matches!(
        with("    example at 0s become 1s\n"),
        StoryboardErrorKind::Expected { expected: "spread", .. }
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
    assert!(matches!(
        with("    move at 2s full\n"),
        StoryboardErrorKind::Expected { expected: "to", .. }
    ));
    assert!(matches!(
        with("    title \"a\" at 1s\n    title \"b\" at 2s\n"),
        StoryboardErrorKind::Repeated("title")
    ));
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
    assert_eq!(
        failure(&with("    replay 13s\n")).0,
        StoryboardErrorKind::Expected { expected: "at", found: "13s".into() }
    );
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
