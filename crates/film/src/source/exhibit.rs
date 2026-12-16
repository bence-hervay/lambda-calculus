//! The exhibits of a showcase: components of the library applied to
//! trivial arguments, from a truth value to a display.
//!
//! Each is built from the component's typed term and the canonical terms
//! of its arguments, so it is exactly what the library's tests reduce and
//! compare with the component's native twin, and linked as the library
//! links what it runs: every definition it uses bound once, outside.

use std::rc::Rc;

use lambda_library::components::display::grid::{Canvas, Path, Shape, Write};
use lambda_library::components::display::interleaved::{Cycles, Layout};
use lambda_library::components::display::pixel::{Binary, PixelSize};
use lambda_library::components::display::text::{GlyphSet, PageState, TextLayout};
use lambda_library::number::{Floating, Integer};
use lambda_library::{Components, Library};
use lambda_reduce::DEFAULT_NODE_LIMIT;
use lambda_term::{Node, TermId, TermStore};

use super::Ribbon;

/// A component applied to trivial arguments.
#[derive(Clone, Copy, Debug)]
pub struct Exhibit {
    /// The name a storyboard calls it by.
    pub name: &'static str,
    /// What it shows, in a few words.
    pub description: &'static str,
    /// How many arguments the component is applied to.
    arguments: u32,
    /// The display its term reduces to, if a film unfolds it into its
    /// screen.
    screen: Option<Ribbon>,
    /// The interleaved display its term reduces to, if it draws on one:
    /// its pixels across and down and its cycles a pixel.
    interleaved: Option<(Shape, u32)>,
    build: fn(&Components, &mut TermStore) -> TermId,
}

impl Exhibit {
    /// Where the cells of the display its term reduces to lie in its
    /// diagram, if a film unfolds that display into its screen.
    #[must_use]
    pub const fn screen(&self) -> Option<Ribbon> {
        self.screen
    }

    /// The layout of the interleaved display its term reduces to, if it
    /// draws on one, which a film averages over blocks and shows at its
    /// calibration.
    #[must_use]
    pub fn interleaved(&self) -> Option<Layout> {
        let (shape, cycles) = self.interleaved?;
        let cycles = Cycles::new(cycles).expect("a cycle at least");
        Some(Layout::new(shape, cycles).expect("a pixel at least"))
    }

    /// Its term as written, unlinked, built in `store`, which holds the
    /// library's terms under the handles `components` knows them by.
    #[must_use]
    pub fn written(&self, components: &Components, store: &mut TermStore) -> TermId {
        (self.build)(components, store)
    }

    /// Its term, built and linked in the store of `library`.
    #[must_use]
    pub fn build(&self, components: &Components, library: &mut Library) -> TermId {
        self.linked(components, library).term
    }

    /// Its term, built in the store of `library`: the component linked,
    /// every definition it uses bound once around it, and applied to its
    /// arguments written out. An argument is a value, never linked: a
    /// value that is equal to a definition, as the numeral zero is to
    /// `false`, stays a value of its own.
    #[must_use]
    pub fn linked(&self, components: &Components, library: &mut Library) -> Applied {
        let written = self.written(components, library.store_mut());
        let (component, arguments) = self.split(library.store(), written);
        let mut term = library.link(component).term;
        let store = library.store_mut();
        for &argument in arguments.iter().rev() {
            term = store.app(term, argument);
        }
        Applied { term, arguments: self.arguments }
    }

    /// The component of its term as written, and its arguments, the last
    /// first.
    fn split(&self, store: &TermStore, written: TermId) -> (TermId, Vec<TermId>) {
        let mut arguments = Vec::with_capacity(self.arguments as usize);
        let mut component = written;
        for _ in 0..self.arguments {
            let Node::App(function, argument) = store.node(component) else {
                panic!("{} is applied to {} arguments", self.name, self.arguments);
            };
            arguments.push(argument);
            component = function;
        }
        (component, arguments)
    }
}

/// A component linked and applied to its arguments.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Applied {
    /// The term.
    pub term: TermId,
    /// How many arguments the linked component is applied to, the last
    /// outermost.
    pub arguments: u32,
}

fn single(value: f32) -> Floating<24, 8> {
    Floating::from_f32(value)
}

/// A float of eight bits, one of sign, four of exponent and three of
/// fraction, the smallest that holds 1.5, 2.25 and their sum exactly.
fn eighth(bits: u64) -> Floating<4, 4> {
    Floating::from_bits(bits).expect("eight bits")
}

/// The float of eight bits nearest `value`.
fn small(value: f64) -> Floating<4, 4> {
    Floating::<53, 11>::from_f64(value).convert::<4, 4>()
}

/// The cells of a display five by five, its pixels `size` deep.
const fn five_by_five(size: u32) -> Ribbon {
    let Ok(size) = PixelSize::new(size) else { panic!("a pixel size") };
    Ribbon { size, shape: FIVE_BY_FIVE }
}

/// A display five by five.
const FIVE_BY_FIVE: Shape = Shape { columns: 5, rows: 5 };

/// The pixels of a λ five by five, as columns and rows.
const LAMBDA: [(u32, u32); 7] = [(0, 0), (1, 1), (2, 2), (1, 3), (3, 3), (0, 4), (4, 4)];

/// The pixels of a ring five by five, as columns and rows: four segments
/// of three, the top, the right side, the bottom and the left side, the
/// corners left out.
const RING: [(u32, u32); 12] = [
    (1, 0),
    (2, 0),
    (3, 0),
    (4, 1),
    (4, 2),
    (4, 3),
    (3, 4),
    (2, 4),
    (1, 4),
    (0, 3),
    (0, 2),
    (0, 1),
];

/// The pixels at `points` written one after another on a display of five
/// by five, all off, of pixels of `size`.
fn drawn(
    points: &[(u32, u32)],
    size: u32,
    components: &Components,
    store: &mut TermStore,
) -> TermId {
    let binary = Binary::new(PixelSize::new(size).expect("a pixel size"));
    let canvas = Canvas::filled(FIVE_BY_FIVE, binary.off()).expect("twenty-five pixels");
    let writes: Vec<Write> = points
        .iter()
        .map(|&(column, row)| Write {
            column: Path::to(column, 5).expect("a column"),
            row: Path::to(row, 5).expect("a row"),
            shade: binary.on(),
        })
        .collect();
    let run = components.display.grid.run().apply_to(canvas, store);
    run.apply_to(writes, store).term().term()
}

/// The pixels at `points`, as columns and rows, drawn on a blank
/// interleaved display of `shape`, each pixel `cycles` cycles across.
fn drawn_interleaved(
    (shape, cycles): (Shape, u32),
    points: &[(u64, u64)],
    components: &Components,
    store: &mut TermStore,
) -> TermId {
    let cycles = Cycles::new(cycles).expect("a cycle at least");
    let layout = Layout::new(shape, cycles).expect("a pixel at least");
    let canvas = layout.canvas(store, DEFAULT_NODE_LIMIT).expect("a small canvas");
    let draw = components.display.interleaved.draw().apply(&canvas, store);
    draw.apply_to(points.to_vec(), store).term().term()
}

/// The display the card on drawing draws on, and the pixels it draws, as
/// columns and rows: an X across a display three by three, its corners and
/// its centre, down each column from the left, each pixel three cycles
/// across, so that its picture reads plainly.
const DRAWING: ((Shape, u32), [(u64, u64); 5]) =
    ((Shape { columns: 3, rows: 3 }, 3), [(0, 0), (0, 2), (1, 1), (2, 0), (2, 2)]);

/// The matrix and the vector the card on linear algebra multiplies, row
/// after row, so that their product, \[6, 7\], reads plainly.
const PRODUCT: ([[i64; 2]; 2], [i64; 2]) = ([[2, 2], [1, 3]], [1, 2]);

fn integers<const N: usize>(values: [i64; N]) -> [Integer; N] {
    values.map(Integer::from)
}

/// Every exhibit, from the simplest up.
pub const EXHIBITS: &[Exhibit] = &[
    Exhibit {
        name: "not-true",
        description: "not true: a truth value",
        arguments: 1,
        screen: None,
        interleaved: None,
        build: |components, store| {
            components.logic.boolean.not().apply_to(true, store).term().term()
        },
    },
    Exhibit {
        name: "church-add",
        description: "3 + 5 in Church numerals",
        arguments: 2,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let add = components.natural.church.add().apply_to(3, store);
            add.apply_to(5, store).term().term()
        },
    },
    Exhibit {
        name: "church-multiply",
        description: "2 × 3 in Church numerals",
        arguments: 2,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let multiply = components.natural.church.multiply().apply_to(2, store);
            multiply.apply_to(3, store).term().term()
        },
    },
    Exhibit {
        name: "binary-add",
        description: "12 + 8 in binary",
        arguments: 2,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let add = components.natural.binary.add().apply_to(12u64, store);
            add.apply_to(8u64, store).term().term()
        },
    },
    Exhibit {
        name: "binary-subtract",
        description: "4104 − 2056 in binary",
        arguments: 2,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let subtract = components.natural.binary_arithmetic.subtract();
            let subtract = subtract.apply_to(4104u64, store);
            subtract.apply_to(2056u64, store).term().term()
        },
    },
    Exhibit {
        name: "multiply-add",
        description: "10 + 3 × −2, the step of every product",
        arguments: 3,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let step = components.model.llama.multiply_add().apply_to(Integer::from(3), store);
            let step = step.apply_to(Integer::from(-2), store);
            step.apply_to(Integer::from(10), store).term().term()
        },
    },
    Exhibit {
        name: "float-add",
        description: "1.5 + 2.25 in binary32",
        arguments: 3,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let add = components.float.arithmetic.add::<24, 8>().apply_to((), store);
            let add = add.apply_to(single(1.5), store);
            add.apply_to(single(2.25), store).term().term()
        },
    },
    Exhibit {
        name: "float8-add",
        description: "1.5 + 2.25 in floats of eight bits",
        arguments: 3,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let add = components.float.arithmetic.add::<4, 4>().apply_to((), store);
            // 1.5 is 1.100 × 2⁰ and 2.25 is 1.001 × 2¹: a sign bit, the
            // exponent biased by 7 and the fraction, 0 0111 100 and
            // 0 1000 001.
            let add = add.apply_to(eighth(0x3C), store);
            add.apply_to(eighth(0x41), store).term().term()
        },
    },
    Exhibit {
        name: "matrix-product",
        description: "the matrix of the card on linear algebra times its vector",
        arguments: 2,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let (matrix, vector) = PRODUCT;
            let apply = components.data.matrix.integer_apply::<2, 2>();
            let apply = apply.apply_to(matrix.map(integers), store);
            apply.apply_to(integers(vector), store).term().term()
        },
    },
    Exhibit {
        name: "softmax-quarters",
        description: "softmax of (0, ln 3) in binary32, a quarter and three",
        arguments: 1,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let softmax = components.float.network.softmax::<2>();
            softmax.apply_to([single(0.0), single(3f32.ln())], store).term().term()
        },
    },
    Exhibit {
        name: "softmax-float8",
        description: "softmax of (0, ln 3) in floats of eight bits, a quarter and three",
        arguments: 1,
        screen: None,
        interleaved: None,
        build: |components, store| {
            // ln 3 rounds to 1.125 in eight bits, whose exponential rounds
            // to 3: the weights are a quarter and three exactly.
            let softmax = components.float.network.softmax_float8::<2>();
            softmax.apply_to([small(0.0), small(3f64.ln())], store).term().term()
        },
    },
    Exhibit {
        name: "matrix-vector",
        description: "a matrix times a vector",
        arguments: 2,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let apply = components.data.matrix.integer_apply::<2, 2>();
            let apply = apply.apply_to([integers([1, 2]), integers([3, 4])], store);
            apply.apply_to(integers([1, -1]), store).term().term()
        },
    },
    Exhibit {
        name: "softmax",
        description: "softmax of (1, 2) in binary32",
        arguments: 1,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let softmax = components.float.network.softmax::<2>();
            softmax.apply_to([single(1.0), single(2.0)], store).term().term()
        },
    },
    Exhibit {
        name: "rms-norm",
        description: "RMSNorm of (3, 4)",
        arguments: 4,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let norm = components.float.network.rms_norm::<24, 8, 2>().apply_to((), store);
            let norm = norm.apply_to(single(1e-5), store);
            let norm = norm.apply_to([single(1.0), single(1.0)], store);
            norm.apply_to([single(3.0), single(4.0)], store).term().term()
        },
    },
    Exhibit {
        name: "attention",
        description: "one head of attention over two positions",
        arguments: 4,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let head = components.float.network.attention_head::<2, 2>();
            let head = head.apply_to(single(0.5), store);
            let head = head.apply_to([single(1.0), single(0.0)], store);
            let head =
                head.apply_to([[single(1.0), single(0.0)], [single(0.0), single(1.0)]], store);
            head.apply_to([[single(1.0), single(2.0)], [single(3.0), single(4.0)]], store)
                .term()
                .term()
        },
    },
    Exhibit {
        name: "cache-push",
        description: "a key and a value pushed onto a cache",
        arguments: 3,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let mut cache = lambda_library::KeyValues::<2>::new();
            cache.push(integers([1, 2]), integers([3, 4]));
            let push = components.model.cache.cache_push::<4, 2>().apply_to(cache, store);
            let push = push.apply_to(integers([5, 6]), store);
            push.apply_to(integers([7, 8]), store).term().term()
        },
    },
    Exhibit {
        name: "choose",
        description: "the token of the greatest of four scores, the third",
        arguments: 1,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let choose = components.model.llama.choose();
            choose.apply_to(integers([1, 0, 3, 2]).to_vec(), store).term().term()
        },
    },
    Exhibit {
        name: "pixel-write",
        description: "a pixel lit on a display of two by two",
        arguments: 4,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let binary = Binary::new(PixelSize::new(2).expect("a pixel size"));
            let canvas =
                Canvas::filled(Shape { columns: 2, rows: 2 }, binary.off()).expect("four pixels");
            let write = components.display.grid.write().apply_to(canvas, store);
            let write = write.apply_to(Path::to(1, 2).expect("a column"), store);
            let write = write.apply_to(Path::to(0, 2).expect("a row"), store);
            write.apply_to(binary.on(), store).term().term()
        },
    },
    Exhibit {
        name: "display-lambda",
        description: "a λ drawn on a display of five by five, a pixel at a time",
        arguments: 2,
        screen: Some(five_by_five(2)),
        interleaved: None,
        build: |components, store| drawn(&LAMBDA, 2, components, store),
    },
    Exhibit {
        name: "display-ring",
        description: "a ring drawn on a display of five by five, four segments of three pixels",
        arguments: 2,
        screen: Some(five_by_five(2)),
        interleaved: None,
        build: |components, store| drawn(&RING, 2, components, store),
    },
    Exhibit {
        name: "display-ring-deep",
        description: "a ring drawn on a display of five by five, its pixels two levels deep",
        arguments: 2,
        screen: Some(five_by_five(4)),
        interleaved: None,
        build: |components, store| drawn(&RING, 4, components, store),
    },
    Exhibit {
        name: "display-draw",
        description: "\"Draw (0,0), (0,2), (1,1), (2,0), (2,2)\" on a blank interleaved display of three by three",
        arguments: 2,
        screen: None,
        interleaved: Some(DRAWING.0),
        build: |components, store| drawn_interleaved(DRAWING.0, &DRAWING.1, components, store),
    },
    Exhibit {
        name: "display-text",
        description: "\"hi\" written on a display",
        arguments: 3,
        screen: None,
        interleaved: None,
        build: |components, store| {
            let glyphs = Rc::new(GlyphSet::unscii_8().only(|character| "hi".contains(character)));
            let layout = TextLayout::new(
                glyphs,
                Shape { columns: 2, rows: 1 },
                TextLayout::DEFAULT_LEADING,
                TextLayout::DEFAULT_BINARY,
            )
            .expect("two cells of unscii-8");
            let layout = Rc::new(layout);
            let terminal = layout.term(store, DEFAULT_NODE_LIMIT).expect("a font of two glyphs");
            let append = components.display.text.append().apply(&terminal, store);
            let append = append.apply_to(PageState::empty(&layout), store);
            append.apply_to(b"hi".to_vec(), store).term().term()
        },
    },
];

/// The exhibit called `name`.
#[must_use]
pub fn exhibit(name: &str) -> Option<&'static Exhibit> {
    EXHIBITS.iter().find(|exhibit| exhibit.name == name)
}

#[cfg(test)]
mod tests {
    use lambda_library::StandardLibrary;

    use super::*;

    #[test]
    fn every_exhibit_builds_a_closed_term_and_names_are_unique() {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        for (index, exhibit) in EXHIBITS.iter().enumerate() {
            let term = exhibit.build(&components, &mut library);
            assert_eq!(library.store().free_depth(term).get(), 0, "{}", exhibit.name);
            assert!(EXHIBITS[..index].iter().all(|other| other.name != exhibit.name));
        }
        assert!(exhibit("softmax").is_some());
        assert!(exhibit("everything").is_none());
    }

    #[test]
    fn a_ring_drawn_on_a_display_is_the_ring_at_either_depth() {
        use lambda_library::Encoding;
        use lambda_library::components::display::grid::{Display, Position};
        use lambda_reduce::Fuel;
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        for (name, size) in [("display-ring", 2), ("display-ring-deep", 4)] {
            let term = exhibit(name).unwrap().build(&components, &mut library);
            let normal = library.normalize(term, Fuel::steps(100_000)).unwrap();
            let canvas = Display::decode(library.store(), normal.term).unwrap();
            let binary = Binary::new(PixelSize::new(size).unwrap());
            for row in 0..5 {
                for column in 0..5 {
                    // The edges lit, the corners and the middle not.
                    let edge = row == 0 || row == 4 || column == 0 || column == 4;
                    let corner = (row == 0 || row == 4) && (column == 0 || column == 4);
                    let lit = edge && !corner;
                    let shade = canvas.shade(Position { column, row });
                    assert_eq!(
                        shade,
                        if lit { binary.on() } else { binary.off() },
                        "{name}: {column},{row}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_drawing_reduces_to_the_display_with_its_pixels_lit() {
        use lambda_reduce::Fuel;
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let term = exhibit("display-draw").unwrap().build(&components, &mut library);
        let normal = library.normalize(term, Fuel::steps(100_000)).unwrap();
        let ((shape, cycles), points) = DRAWING;
        let layout = Layout::new(shape, Cycles::new(cycles).unwrap()).unwrap();
        let drawn = layout.drawn(&points).unwrap();
        let expected = drawn.term(library.store_mut(), DEFAULT_NODE_LIMIT).unwrap().term();
        assert_eq!(normal.term, expected);
        // Its X lit, the corners and the centre, the rest not.
        use lambda_library::components::display::grid::Position;
        for row in 0..3 {
            for column in 0..3 {
                let crossed = column == row || column + row == 2;
                assert_eq!(drawn.get(Position { column, row }), crossed, "{column},{row}");
            }
        }
    }

    #[test]
    fn the_cards_on_arithmetic_and_linear_algebra_reduce_to_their_results() {
        use lambda_library::{Binary, Encoding, Natural, Signed, Vector};
        use lambda_reduce::Fuel;
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let mut normal = |name: &str| {
            let term = exhibit(name).unwrap().build(&components, &mut library);
            library.normalize(term, Fuel::steps(100_000)).unwrap().term
        };
        let (difference, product) = (normal("binary-subtract"), normal("matrix-product"));
        let store = library.store();
        assert_eq!(Binary::decode(store, difference).unwrap(), Natural::from(2048u64));
        let (matrix, vector) = PRODUCT;
        let expected = matrix.map(|row| Integer::from(row[0] * vector[0] + row[1] * vector[1]));
        assert_eq!(<Vector<Signed, 2>>::decode(store, product).unwrap(), expected);
        assert_eq!(expected, integers([6, 7]));
    }

    #[test]
    fn an_exhibit_with_a_screen_reduces_to_a_display_of_that_screen() {
        use lambda_library::Encoding;
        use lambda_library::components::display::grid::Display;
        use lambda_reduce::Fuel;
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let mut screens = 0;
        for exhibit in EXHIBITS {
            let Some(screen) = exhibit.screen() else { continue };
            screens += 1;
            let term = exhibit.build(&components, &mut library);
            let normal = library.normalize(term, Fuel::steps(100_000)).unwrap();
            let canvas = Display::decode(library.store(), normal.term).unwrap();
            let decoded = Ribbon { size: canvas.size(), shape: canvas.shape() };
            assert_eq!(screen, decoded, "{}", exhibit.name);
        }
        assert_eq!(screens, 3);
    }

    #[test]
    fn an_exhibit_is_its_component_linked_and_applied_to_its_arguments_written_out() {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        for exhibit in EXHIBITS {
            let written = exhibit.written(&components, library.store_mut());
            let (component, arguments) = exhibit.split(library.store(), written);
            assert_eq!(arguments.len(), exhibit.arguments as usize);
            // Each argument a closed value, and the component a closed
            // term on its own.
            for term in arguments.iter().chain([&component]) {
                assert_eq!(library.store().free_depth(*term).get(), 0, "{}", exhibit.name);
            }
            // The linked component, applied to them as they are.
            let applied = exhibit.linked(&components, &mut library);
            let mut term = applied.term;
            for argument in &arguments {
                let Node::App(function, outermost) = library.store().node(term) else {
                    panic!("{} is an application", exhibit.name);
                };
                assert_eq!(outermost, *argument, "{}", exhibit.name);
                term = function;
            }
            assert_eq!(term, library.link(component).term, "{}", exhibit.name);
        }
    }
}
