//! How the cost of a write grows: with the depth of the tries, and not with
//! the pixels or their size.
//!
//! A write takes the nodes on the way to its pixel apart on the way down
//! and hands each, built again, to the level above on the way back, a few
//! beta-steps a level, and drops the old pixel unread; the rest of the
//! display is shared, untouched. On a square display of side `2^k − 1`,
//! whose tries are perfect and `k − 1` levels deep, writing the last
//! pixel, the deepest, costs a polynomial of degree one in `k`: the
//! logarithm of the side, while the display has `(2^k − 1)²` pixels. At a
//! fixed shape it costs the same at every size of pixel. A program of
//! writes costs what its writes cost and a few beta-steps more, whatever
//! their number. The exact counts are in the
//! [table of closed forms](crate::cost::law).

use lambda_reduce::MachineOptions;

use super::{Canvas, Column, Display, DisplayGrid, Path, Row, Shape, Write, Writes};
use crate::components::display::pixel::{Pixel, PixelSize, Shade};
use crate::cost::law::{Growth, Input, Pattern, Seed, Shape as LawShape, Unit, Workload};
use crate::encoding::Encoding;
use crate::library::Library;
use crate::reference::Specified;
use crate::typed::{Function2, Function4};

/// Contents of every kind: full, one pixel lit, and about half.
const PATTERNS: [Pattern; 3] = [Pattern::Ones, Pattern::Power, Pattern::Random(Seed(1))];

/// The square display of `side` and pixels of `size`, a pixel full where
/// the pattern has a one and empty elsewhere.
fn canvas(pattern: Pattern, side: u32, size: PixelSize) -> Canvas {
    let shape = Shape { columns: side, rows: side };
    let shades = pattern
        .bits(shape.pixels())
        .into_iter()
        .map(|bit| if bit { Shade::full(size) } else { Shade::empty(size) })
        .collect();
    Canvas::new(shape, shades).expect("a filled square has a shade a pixel")
}

/// `display_write display column row full`, the pixel at the last column
/// of the last row unless `middle`, then at the middle one.
fn write_term(
    library: &mut Library,
    write: &Specified<Function4<Display, Column, Row, Pixel, Display>>,
    canvas: &Canvas,
    middle: bool,
) -> lambda_term::TermId {
    let shape = canvas.shape();
    let place = |count: u32| if middle { count / 2 } else { count - 1 };
    let column = Path::to(place(shape.columns), shape.columns).expect("a place on the display");
    let row = Path::to(place(shape.rows), shape.rows).expect("a place on the display");
    let full = Shade::full(canvas.size());
    let store = library.store_mut();
    let display = Display::encode(canvas, store);
    let column = Column::encode(&column, store);
    let row = Row::encode(&row, store);
    let pixel = Pixel::encode(&full, store);
    write
        .term()
        .apply(display, store)
        .apply(column, store)
        .apply(row, store)
        .apply(pixel, store)
        .term()
}

/// The side `2^k − 1` of the display of size `k`.
fn side(input: Input) -> u32 {
    let levels = u32::try_from(input.size).expect("a law's size is small");
    (1 << levels) - 1
}

/// The laws of the group.
pub(super) fn laws(grid: &DisplayGrid) -> Vec<Growth> {
    let write = grid.write();
    let deepest = write.clone();
    let run = grid.run();
    vec![
        Growth {
            name: "display_write (side 2^k - 1, the last pixel)".into(),
            workload: Workload::new(move |library, input| {
                let size = PixelSize::new(PixelSize::MIN).expect("the smallest size");
                let canvas = canvas(input.pattern, side(input), size);
                write_term(library, &deepest, &canvas, false)
            }),
            patterns: PATTERNS.to_vec(),
            sizes: 1..=6,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: LawShape::Polynomial { degree: 1, leading: 12..=18 },
        },
        Growth {
            name: "display_write (pixels of size k, 3 x 3, the middle pixel)".into(),
            workload: Workload::new(move |library, input| {
                let k = u32::try_from(input.size).expect("a law's size is small");
                let size = PixelSize::new(k).expect("a size of the law is a pixel size");
                let canvas = canvas(input.pattern, 3, size);
                write_term(library, &write, &canvas, true)
            }),
            patterns: PATTERNS.to_vec(),
            sizes: 2..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: LawShape::Polynomial { degree: 0, leading: 28..=40 },
        },
        Growth {
            name: "display_run (k writes to the last pixel of 7 x 7)".into(),
            workload: Workload::new(move |library, input| {
                let size = PixelSize::new(PixelSize::MIN).expect("the smallest size");
                let canvas = canvas(input.pattern, 7, size);
                let count = u32::try_from(input.size).expect("a law's size is small");
                let last = Path::to(6, 7).expect("a place on the display");
                let writes: Vec<Write> = (0..count)
                    .map(|index| Write {
                        column: last.clone(),
                        row: last.clone(),
                        shade: if index % 2 == 0 { Shade::full(size) } else { Shade::empty(size) },
                    })
                    .collect();
                run_term(library, &run, &canvas, &writes)
            }),
            patterns: PATTERNS.to_vec(),
            sizes: 1..=8,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: LawShape::Polynomial { degree: 1, leading: 32..=46 },
        },
    ]
}

/// `display_run display writes`.
fn run_term(
    library: &mut Library,
    run: &Specified<Function2<Display, Writes, Display>>,
    canvas: &Canvas,
    writes: &[Write],
) -> lambda_term::TermId {
    let store = library.store_mut();
    let display = Display::encode(canvas, store);
    let writes = Writes::encode(&writes.to_vec(), store);
    run.term().apply(display, store).apply(writes, store).term()
}
