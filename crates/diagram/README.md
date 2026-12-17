# lambda-diagram

Tromp diagrams of lambda terms: a term drawn with nothing but horizontal
and vertical lines, laid out as typed segments, drawn as a bitmap, shrunk
into a frame of any size, and written as PBM, PGM, BMP, PNG, SVG or text.
It builds on `lambda-term`; the `lambda` command, the films and the
benchmark draw through it.

![Binary addition from the component library as a Tromp diagram, cut into bands](../../docs/images/binary-add.png)
<sub>`binary_add` from the library, wrapped into bands like lines of text.</sub>

An abstraction is a horizontal line, a variable a vertical line hanging
from the line of its binder, and an application a link between the
leftmost variables of its two sides. In a terminal, two rows of pixels
make one line of text; here is the fixed-point combinator Y:

```console
$ lambda diagram 'λf. (λx. f (x x)) (λx. f (x x))'
▀█▀▀▀▀▀▀▀▀▀▀▀█▀▀▀▀▀▀▀▀▀
▀█▀▀▀█▀▀▀█▀ ▀█▀▀▀█▀▀▀█▀
 █   █▀▀▀▀   █   █▀▀▀▀
 █▀▀▀▀       █▀▀▀▀
 █▀▀▀▀▀▀▀▀▀▀▀▀
 ▀
```

## Example

```rust
use lambda_diagram::{Anchor, Dimensions, Framing, Height, Layouter, Style, Width, draw, frame};
use lambda_syntax::named;
use lambda_term::TermStore;

let mut store = TermStore::new();
let two = named::parse("λf x. f (f x)", &mut store).unwrap();
// Each of the three variable occurrences owns four columns, less one.
let bitmap = draw(&store, two)?;
assert_eq!(bitmap.to_string().lines().next(), Some("###########"));

// Forty doublings: a picture far too wide to draw, measured on the graph
// in no time, and refused before anything is allocated for it.
let mut term = two;
for _ in 0..40 {
    term = store.app(term, term);
}
let extent = Layouter::new(Style::Standard).extent(&store, term);
assert_eq!(extent.width, 4 * 3 * (1 << 40) - 1);
assert!(draw(&store, term).is_err());

// Drawn into a frame instead: every pixel is how much of its part is lit.
let size = Dimensions::new(Width::new(64), Height::new(16));
let greymap = frame(&store, term, Framing::Stretch { frame: size, anchor: Anchor::Centre })?;
assert_eq!(greymap.dimensions(), size);
# Ok::<(), lambda_diagram::Error>(())
```

## What is inside

| path                   | holds |
|------------------------|-------|
| `src/layout/`          | from a term to the segments of its diagram, and its extent, measured on the graph |
| `src/diagram/`         | a diagram as data: its segments and what each stands for, in two styles |
| `src/geometry/`        | the coordinates, sizes and scales of a picture and the lines drawn in it |
| `src/bitmap/`          | one-bit pictures, and the limit on their pixels |
| `src/greymap/`         | pictures with 256 greys |
| `src/frame/`           | a picture shrunk or cut into bands to fit a frame of a chosen size, every pixel counted exactly |
| `src/export/`          | PBM, PGM, BMP, PNG, SVG and text |
| `src/render/`          | from a term to a file, in a format chosen while the program runs |
| `src/specification/`   | the diagrams by the rules Tromp published, written for obviousness, that everything is tested against |
| `src/error.rs`         | everything that can go wrong between a term and a file |
| `src/testing.rs`       | what the unit tests of more than one module need |
| `examples/`            | the throughput of layout, drawing and export, and one frame of a term shaped like a model's weights |
| `tests/`               | every way to a picture against the specification, the published examples, pictures derived by hand, invariants, costs counted, limits and deep terms |

## Measuring

Claims about speed come from the benchmark's `diagram` family, which draws
the frames of a run as a film does and checks them. `examples/throughput.rs`
stays beside it as a tool for working on this crate: it times layout,
drawing, export and framing apart, on terms chosen to stress each, so that
a change to one stage shows where it went.

## See also

- `cargo doc -p lambda-diagram --open`: the reference, with the rules of
  the picture.
- `lambda diagram --help` and `lambda frames --help`.
- [Tromp's page on lambda diagrams](https://tromp.github.io/cl/diagrams.html).
- [The workspace README](../../README.md).
