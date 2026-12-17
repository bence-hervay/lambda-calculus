# lambda-film

Films of reductions: a storyboard in, frames out, every picture the Tromp
diagram of an actual state of an actual reduction, or one state turning into
the next. It builds on every crate below it, from `lambda-term` to
`lambda-emulate`, and nothing builds on it.

![Eight library components on their cards, with the term of a whole language model rising behind them](../../docs/images/film-components.png)

<sub>From [`stories.film`](storyboards/stories.film): eight components of the library, each
a term reduced on its card, and behind them the term of stories260K about to write.</sub>

The whole film that storyboard makes is [on YouTube](https://youtu.be/t157vcy1nFY).

## A storyboard

A storyboard is a text of entries: the film, a palette, its shots one after
another, and in each the layers it shows. This is most of
[`church-add.film`](storyboards/church-add.film):

```text
film 1920x1080 60fps
    background #000000
    plain      #f0f0f0
    font       unscii-8 scale 3
    counter    bottom-right

palette
    variable 0  argument 220

shot add 18.5s

layer add/main
    source  term "church_add (λf x. f (f x)) (λf x. f x)"
    engine  stepper normal-order
    steps   each 3s
    style   move hold 25% tint mix smoother
    mark    variable redex
    mark    argument argument
    camera  at 0s fit whole keep margin 10%
    follow  0.4s
    caption 0.2s..18.3s "2 + 1, one beta-step at a time" top
```

| directive | what it does |
|-----------|--------------|
| `film`    | the size and rate of every frame, its colours, the font and where the count of beta-steps stands |
| `palette` | names for hues, in degrees |
| `shot`    | a stretch of the film, so long |
| `layer`   | a rectangle of the screen during a shot, which shows one reduction |
| `source`  | what is reduced: a term, an exhibit of the library, or a run of a model, as its term or its page |
| `engine`  | the stepper, one beta-step at a time on a strategy, or the machine |
| `steps`   | how fast the reduction goes: here one beta-step every three seconds |
| `style`   | how a step is shown: one motion, a quarter of it held while its parts light up and go back to rest |
| `mark`    | a part of each step coloured with a hue of the palette |
| `camera`  | what the camera looks at from a time on, and how it fits it |
| `follow`  | how quickly the camera follows what it looks at |
| `caption` | a text written over the layer from one time to another |

## Example

Read a storyboard, go to its last frame and draw it: sRGB bytes, three a
pixel, row after row.

```rust
use lambda_film::storyboard::read;
use lambda_film::time::FrameIndex;
use lambda_film::Director;

let text = "\
film 320x180 10fps
    counter off

shot only 2s

layer only/main
    source term \"(λx. x x) (λy. y)\"
    steps  each 1s
";
let storyboard = read(text).map_err(|error| error.render(text))?;
let mut director = Director::new(storyboard)?;
assert_eq!(director.frames(), 20);
let last = FrameIndex::new(19);
director.seek(last)?;
let pixels = director.draw(last)?;
assert_eq!(pixels.len(), 320 * 180 * 3);
assert!(pixels.iter().any(|&byte| byte > 0));

// A mistake is an error that says where it is.
let wrong = text.replace("steps", "stpes");
let error = read(&wrong).unwrap_err();
assert_eq!(error.render(&wrong).lines().next(), Some("8:5: a layer has no directive \"stpes\""));
# Ok::<(), Box<dyn std::error::Error>>(())
```

## Rendering

The `lambda-film` program's `render` draws a storyboard into a video through
ffmpeg, or some of its frames into PNG files:

```sh
cargo run --release -p lambda-film -- render crates/film/storyboards/church-add.film add.mp4
cargo run --release -p lambda-film -- render STORYBOARD DIRECTORY --stills 0,90,180
cargo run --release -p lambda-film -- render crates/film/storyboards/stories.film stories.mp4
```

A run of a model names its files by paths under a directory of models:
`--models DIRECTORY`, or else `$LAMBDA_MODELS`, or else `models`, where
[docs/models.md](../../docs/models.md) puts them at the repository's root.
`stories.film` reads `stories260K/stories260K.bin` and
`stories260K/tok512.bin`, the files of `karpathy/tinyllamas` on Hugging Face.
`--smaller N` and `--larger N` draw the film at a fraction or a multiple of
its size; `lambda-film render --help` says what every option does. `run`
makes and measures a run a storyboard names, and `exhibits` lists what
showing each exhibit would take.

## What is inside

| path                | what it holds |
|---------------------|---------------|
| `src/storyboard/`   | the text a person writes, read and checked |
| `src/time/`         | seconds, frames, easings |
| `src/colour/`       | sRGB values mixed as they are, hues at full saturation |
| `src/schedule/`     | how far a reduction has gone at each frame |
| `src/camera/`       | which part of a picture a layer shows |
| `src/source/`       | the reductions: terms, exhibits, runs of models and their pages |
| `src/picture/`      | a term's diagram as labelled runs of pixels |
| `src/motion/`       | a beta-step as one morph of its lines |
| `src/raster/`       | exact areas, layers, text |
| `src/director/`     | frame after frame: each layer's reduction, camera and picture, cards, captions and the counter |
| `src/output/`       | ffmpeg and PNG |
| `src/bin/lambda-film/` | the program: `render` a storyboard; `run`, a run a storyboard names, made and measured; `exhibits`, what showing each exhibit would take |
| `storyboards/`      | the films: Church addition, 2 × (1 + 1), a showcase of the library, and stories260K writing |

## See also

- `cargo doc -p lambda-film --open`: the reference; its `storyboard` module
  lists every entry and directive.
- [The top-level README](../../README.md).
