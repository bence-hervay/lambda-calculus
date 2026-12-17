//! Reading a run and the layers that show its term or its page.

use super::*;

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
    assert_eq!(
        with(page, "stretch 1s").0,
        StoryboardErrorKind::Expected { expected: "at", found: "1s".into() }
    );
    assert_eq!(with(page, "stretch at 1s").0, StoryboardErrorKind::Missing("over"));
    assert_eq!(with(page, "turn hue 120 at 1s").0, StoryboardErrorKind::Missing("over"));
    assert_eq!(
        with(page, "turn hue 120 at 1s over 1s back 3s over 1s").0,
        StoryboardErrorKind::Expected { expected: "at", found: "3s".into() }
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
    assert_eq!(
        with(page, "contrast 1s").0,
        StoryboardErrorKind::Expected { expected: "at", found: "1s".into() }
    );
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
    assert_eq!(
        with("whiten 0.5s"),
        StoryboardErrorKind::Expected { expected: "at", found: "0.5s".into() }
    );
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
fn a_run_s_files_are_kept_as_the_storyboard_names_them() {
    // Relative, to be found under a directory of models; the home
    // directory for `~/`.
    let stories = &crate::storyboard::stories().runs[0];
    assert_eq!(stories.model, std::path::Path::new("stories260K/stories260K.bin"));
    assert_eq!(stories.tokenizer, std::path::Path::new("stories260K/tok512.bin"));
    let run = "run r\n    model ~/m.bin\n    tokenizer t.bin\n";
    let home = std::path::PathBuf::from(std::env::var_os("HOME").unwrap());
    let spec = &read(&format!("{FILM}{run}shot a 1s\n")).unwrap().runs[0];
    assert_eq!(spec.model, home.join("m.bin"));
}
