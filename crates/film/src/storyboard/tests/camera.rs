//! Reading a layer's cameras.

use super::*;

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
