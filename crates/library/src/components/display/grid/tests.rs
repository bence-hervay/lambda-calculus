use lambda_diagram::{
    Bitmap, BitmapError, Column as PictureColumn, Dimensions, Height, Pixel as Dot, PixelLimit,
    Row as PictureRow, Width, draw,
};
use lambda_reduce::{Stepper, Strategy};
use lambda_term::{Node, TermStore};

use super::read::{row_slots, texture_bands};
use super::*;
use crate::StandardLibrary;
use crate::components::display::pixel::{Binary, Gradient, PixelSize};
use crate::testing::FUEL;

fn size(k: u32) -> PixelSize {
    PixelSize::new(k).unwrap()
}

/// A canvas whose shades run over the whole ladder, unevenly.
fn varied(size: PixelSize, shape: Shape) -> Canvas {
    let ladder = size.ladder();
    let shades = (0..shape.rows)
        .flat_map(|row| (0..shape.columns).map(move |column| (column, row)))
        .map(|(column, row)| ladder[(column * 7 + row * 13 + column * row) as usize % ladder.len()])
        .collect();
    Canvas::new(shape, shades).unwrap()
}

#[test]
fn a_trie_puts_every_cell_once_in_pre_order() {
    for count in 1..=70 {
        let nodes = trie::nodes(count);
        let deepest = nodes.iter().map(|node| node.level).max();
        assert_eq!(deepest, Some(trie::height(count)), "{count}");
        let mut children: Vec<usize> =
            nodes.iter().flat_map(|node| [node.first, node.second]).flatten().collect();
        children.sort_unstable();
        assert_eq!(children, (1..count).collect::<Vec<_>>(), "{count}");
        for (index, node) in nodes.iter().enumerate() {
            for child in [node.first, node.second].into_iter().flatten() {
                assert!(child > index);
                assert_eq!(nodes[child].level, node.level + 1);
            }
        }
    }
    let heights: Vec<u32> = [1, 2, 3, 4, 7, 8, 15, 16, 64].map(trie::height).to_vec();
    assert_eq!(heights, [0, 1, 1, 2, 2, 3, 3, 4, 6]);
}

#[test]
fn a_canvas_that_cannot_be_made_is_refused() {
    let (two, three) = (Shade::empty(size(2)), Shade::empty(size(3)));
    let shape = Shape { columns: 2, rows: 1 };
    assert_eq!(
        Canvas::new(Shape { columns: 0, rows: 3 }, vec![]),
        Err(CanvasError::Empty(Shape { columns: 0, rows: 3 }))
    );
    assert_eq!(Canvas::new(shape, vec![two]), Err(CanvasError::Length { expected: 2, found: 1 }));
    assert_eq!(
        Canvas::new(shape, vec![two, three]),
        Err(CanvasError::MixedSizes {
            position: Position { column: 1, row: 0 },
            expected: size(2),
            found: size(3)
        })
    );
    let mut canvas = Canvas::filled(shape, two).unwrap();
    let off = Position { column: 2, row: 0 };
    assert_eq!(canvas.set(off, two), Err(CanvasError::OutOfBounds { position: off, shape }));
    assert_eq!(
        canvas.set(Position { column: 0, row: 0 }, three).unwrap_err().to_string(),
        "the pixel at (0, 0) has size k = 3; the display's are k = 2"
    );
}

#[test]
fn a_display_decodes_to_its_canvas() {
    let mut store = TermStore::new();
    for (k, columns, rows) in [(2, 1, 1), (2, 5, 1), (2, 1, 5), (3, 4, 3), (4, 7, 6)] {
        let canvas = varied(size(k), Shape { columns, rows });
        let term = Display::encode(&canvas, &mut store);
        assert_eq!(term.decode(&store), Ok(canvas));
    }
}

#[test]
fn a_display_is_read_back_from_its_picture() {
    let mut store = TermStore::new();
    for (k, columns, rows) in
        [(2, 1, 1), (2, 6, 1), (2, 1, 6), (2, 9, 7), (3, 5, 4), (4, 4, 4), (5, 3, 2)]
    {
        let size = size(k);
        let shape = Shape { columns, rows };
        let canvas = varied(size, shape);
        let term = Display::encode(&canvas, &mut store).term();
        let picture = draw(&store, term).unwrap();
        assert_eq!(read(&picture, size, shape), Ok(canvas), "{size}, {shape}");
        // The rows are equally wide, so a ribbon cut into as many bands shows them stacked.
        assert_eq!(
            u64::from(picture.dimensions().width.get()) + 1,
            4 * u64::from(rows) * row_slots(size, shape)
        );
    }
}

#[test]
fn a_pixel_that_is_not_closed_is_refused() {
    let mut store = TermStore::new();
    let shade = Shade::empty(size(2));
    // A one-pixel display whose pixel has lost its own binder, its keeper
    // bound by the node instead.
    let pixel = pixel::term::pixel(&mut store, shade);
    let cell = trie_term(&mut store, &[pixel]);
    let term = trie_term(&mut store, &[cell]);
    let error = Display::decode(&store, term).unwrap_err();
    assert_eq!(error.found, Found::Body);
    let canonical =
        Display::encode(&Canvas::filled(Shape { columns: 1, rows: 1 }, shade).unwrap(), &mut store);
    assert_ne!(canonical.term(), term);
}

#[test]
fn rows_of_different_lengths_are_refused_where_they_differ() {
    let mut store = TermStore::new();
    let shade = Shade::empty(size(2));
    let pixel = Pixel::encode(&shade, &mut store).term();
    let long = trie_term(&mut store, &[pixel, pixel]);
    let short = trie_term(&mut store, &[pixel]);
    let term = trie_term(&mut store, &[long, short]);
    assert_eq!(
        Display::decode(&store, term),
        Err(DecodeError::new(Display::signature(), Found::Length { expected: 2, found: 1 }, short)
            .within(DecodeStep::Element(1)))
    );
    let identity = {
        let variable = store.var(lambda_term::Index::ZERO);
        store.abs(variable)
    };
    assert_eq!(Display::decode(&store, identity).unwrap_err().found, Found::Body);
}

#[test]
fn a_picture_of_another_display_is_refused_where_it_differs() {
    let mut store = TermStore::new();
    let size = size(2);
    let shape = Shape { columns: 2, rows: 1 };
    let canvas = Canvas::filled(shape, Shade::empty(size)).unwrap();
    let term = Display::encode(&canvas, &mut store).term();
    let picture = draw(&store, term).unwrap();
    let width = picture.dimensions().width.get();
    assert_eq!(
        read(&picture, size, Shape { columns: 3, rows: 1 }),
        Err(ReadError::Width {
            expected: 4 * 2 * row_slots(size, Shape { columns: 3, rows: 1 }) as u32 / 2 - 1,
            found: width
        })
    );
    let bands = texture_bands(size, shape);
    let short = Bitmap::new(
        Dimensions { width: Width::new(width), height: Height::new(2 * bands.end()) },
        PixelLimit::DEFAULT,
    )
    .unwrap();
    assert_eq!(
        read(&short, size, shape),
        Err(ReadError::Height { needed: 2 * bands.end() + 1, found: 2 * bands.end() })
    );

    // The pixel at (1, 0): its own slots start after the row's selector,
    // one pitch and its own selector. Its fourth slot is dark.
    let first = 1 + size.pitch().0 + 1;
    let stem = PictureColumn::new(4 * (first + 3) + 1);
    let position = Position { column: 1, row: 0 };
    let mut uneven = picture.clone();
    uneven.set(stem, PictureRow::new(2 * bands.end() - 1), Dot::Lit);
    assert_eq!(read(&uneven, size, shape), Err(ReadError::Uneven { position, band: *bands.end() }));
    let mut unknown = picture;
    for band in bands {
        unknown.set(stem, PictureRow::new(2 * band - 1), Dot::Lit);
    }
    assert_eq!(read(&unknown, size, shape), Err(ReadError::Unknown { position }));
    assert_eq!(ReadError::Unknown { position }.to_string(), "the pixel at (1, 0) shows no shade");
}

#[test]
fn a_path_leads_to_its_cell_in_every_trie_it_fits() {
    for count in 1..=70 {
        for index in 0..count {
            let path = Path::to(index, count).unwrap();
            assert_eq!(path.index_in(count), Some(index), "{index} of {count}");
            let counts = path.counts().unwrap();
            assert!(counts.contains(&u64::from(count)), "{path}: {counts:?} lacks {count}");
            for other in 1..=140 {
                let fits = path.index_in(other).is_some();
                assert_eq!(fits, counts.contains(&u64::from(other)), "{path} in {other}");
            }
        }
    }
    assert_eq!(Path::to(0, 4), Path::to(0, 5));
    assert_eq!(Path::to(3, 3), Err(NoSuchCell { index: 3, count: 3 }));
    assert_eq!(Path::to(2, 7).unwrap().to_string(), "first/3 first/3 here/1, under 0");
    assert_eq!(Path::to(1, 6).unwrap().to_string(), "first/3 here/3, under 1");
}

#[test]
fn a_lens_decodes_to_its_path_and_nothing_else_does() {
    let mut store = TermStore::new();
    for count in [1, 2, 3, 5, 8, 13] {
        for index in 0..count {
            let path = Path::to(index, count).unwrap();
            assert_eq!(Column::encode(&path, &mut store).decode(&store), Ok(path.clone()));
            assert_eq!(Row::encode(&path, &mut store).decode(&store), Ok(path));
        }
    }
    let parse = |text: &str, store: &mut TermStore| {
        lambda_syntax::de_bruijn::parse(text, store, lambda_syntax::de_bruijn::IndexBase::Zero)
            .unwrap()
    };
    // The lenses of the only cell of a trie of one: the column's sets it,
    // the row's hands it to the function and builds the node again with
    // what that hands on. The same with the cell under a binder, which no
    // trie of a single cell has.
    let only = parse("λ λ 0 (λ λ λ 0 (λ 0 5)) (λ 0)", &mut store);
    assert_eq!(Column::decode(&store, only), Ok(Path::to(0, 1).unwrap()));
    let changed = parse("λ λ 0 (λ λ λ 4 2 (λ 1 (λ 0 1))) (λ 0)", &mut store);
    assert_eq!(Row::decode(&store, changed), Ok(Path::to(0, 1).unwrap()));
    let wrapped = parse("λ λ 0 (λ λ λ 0 (λ 0 (λ 6))) (λ 0)", &mut store);
    assert_eq!(Column::decode(&store, wrapped).unwrap_err().found, Found::Body);
    // A lens of the other kind, a cell given to the wrong function, a
    // selector that takes no continuation, and no selector at all.
    assert_eq!(Row::decode(&store, only).unwrap_err().found, Found::Body);
    assert_eq!(Column::decode(&store, changed).unwrap_err().found, Found::Body);
    let other = parse("λ λ 0 (λ λ λ 3 2 (λ 1 (λ 0 1))) (λ 0)", &mut store);
    assert_eq!(Row::decode(&store, other).unwrap_err().found, Found::Body);
    let eager = parse("λ λ 0 (λ λ 3 1 (λ 0 1)) (λ 0)", &mut store);
    assert_eq!(Row::decode(&store, eager).unwrap_err().found, Found::Body);
    let bare = parse("λ 0", &mut store);
    assert_eq!(Row::decode(&store, bare).unwrap_err().found, Found::Body);
}

#[test]
fn a_write_off_the_display_has_no_meaning() {
    let size = size(2);
    let canvas = Canvas::filled(Shape { columns: 3, rows: 2 }, Shade::empty(size)).unwrap();
    let full = Shade::full(size);
    let (column, row) = (Path::to(1, 3).unwrap(), Path::to(1, 2).unwrap());
    assert!(written(canvas.clone(), &column, &row, full).is_some());
    assert_eq!(written(canvas.clone(), &Path::to(5, 6).unwrap(), &row, full), None);
    assert_eq!(written(canvas.clone(), &column, &column, full), None);
    assert_eq!(written(canvas, &column, &row, Shade::full(PixelSize::new(3).unwrap())), None);
}

#[test]
fn a_write_changes_its_pixel_at_every_place_and_nothing_else() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let write = components.display.grid.write();
    for (k, columns, rows) in [(2, 5, 4), (3, 4, 3)] {
        let size = size(k);
        let shape = Shape { columns, rows };
        let canvas = varied(size, shape);
        let shade = Shade::new(size, 2, 1, 0).unwrap();
        for row in 0..rows {
            for column in 0..columns {
                let store = library.store_mut();
                let display = Display::encode(&canvas, store);
                let column_path = Path::to(column, columns).unwrap();
                let row_path = Path::to(row, rows).unwrap();
                let term = write
                    .term()
                    .apply(display, store)
                    .apply(Column::encode(&column_path, store), store)
                    .apply(Row::encode(&row_path, store), store)
                    .apply(Pixel::encode(&shade, store), store);
                let mut expected = canvas.clone();
                expected.set(Position { column, row }, shade).unwrap();
                assert_eq!(
                    library.evaluate(term, FUEL),
                    Ok(expected),
                    "({column}, {row}) of {shape}"
                );
            }
        }
    }
}

#[test]
fn a_program_of_writes_draws_its_picture() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let write = components.display.grid.write();
    let size = size(2);
    let shape = Shape { columns: 7, rows: 7 };
    let mut expected = Canvas::filled(shape, Shade::empty(size)).unwrap();
    let full = Shade::full(size);
    let store = library.store_mut();
    let pixel = Pixel::encode(&full, store);
    let mut program = Display::encode(&expected, store);
    for index in 0..7 {
        for column in [index, 6 - index] {
            let place = |count| Path::to(if count == 7 { column } else { index }, 7).unwrap();
            program = write
                .term()
                .apply(program, store)
                .apply(Column::encode(&place(7), store), store)
                .apply(Row::encode(&Path::to(index, 7).unwrap(), store), store)
                .apply(pixel, store);
            expected.set(Position { column, row: index }, full).unwrap();
        }
    }
    let normal = library.normalize(program.term(), FUEL).unwrap();
    assert_eq!(Display::decode(library.store(), normal.term), Ok(expected.clone()));
    let picture = draw(library.store(), normal.term).unwrap();
    assert_eq!(read(&picture, size, shape), Ok(expected));
}

#[test]
fn the_laws_of_the_group_hold() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    for law in laws::laws(&components.display.grid) {
        law.check(&mut library, FUEL).unwrap();
    }
}

/// A program on a display of `shape`: every place on a diagonal and back,
/// then one place written twice, in shades over the ladder.
fn diagonal_program(size: PixelSize, shape: Shape) -> Vec<Write> {
    let ladder = size.ladder();
    let mut writes = Vec::new();
    let diagonal = shape.columns.min(shape.rows);
    for step in 0..diagonal {
        for (column, row) in [(step, step), (shape.columns - 1 - step, step)] {
            writes.push(Write {
                column: Path::to(column, shape.columns).unwrap(),
                row: Path::to(row, shape.rows).unwrap(),
                shade: ladder[(column * 5 + row * 3) as usize % ladder.len()],
            });
        }
    }
    let last = writes[0].clone();
    writes.push(Write { shade: Shade::full(size), ..last });
    writes
}

#[test]
fn a_program_of_writes_decodes_to_itself_and_nothing_else() {
    let mut store = TermStore::new();
    for shape in [Shape { columns: 1, rows: 1 }, Shape { columns: 5, rows: 4 }] {
        let writes = diagonal_program(size(2), shape);
        assert_eq!(Writes::encode(&writes, &mut store).decode(&store), Ok(writes.clone()));
        let none: Vec<Write> = Vec::new();
        assert_eq!(Writes::encode(&none, &mut store).decode(&store), Ok(none));
    }
    let parse = |text: &str, store: &mut TermStore| {
        lambda_syntax::de_bruijn::parse(text, store, lambda_syntax::de_bruijn::IndexBase::Zero)
            .unwrap()
    };
    // No binder, a write with one selector of two, a write whose rest is
    // not a program, and another head.
    let applied = parse("(λ 0) (λ 0)", &mut store);
    assert_eq!(
        Writes::decode(&store, applied).unwrap_err().found,
        Found::Binders { expected: 1, found: 0 }
    );
    let half = parse("λ 0 (λ 0) (λ 0)", &mut store);
    assert_eq!(Writes::decode(&store, half).unwrap_err().found, Found::Body);
    let written = Writes::encode(&writes_of_one(), &mut store).term();
    let Node::Abs(body) = store.node(written) else { unreachable!() };
    let Node::App(selectors, _) = store.node(body) else { unreachable!() };
    let variable = store.var(lambda_term::Index::ZERO);
    let unended = store.app(selectors, variable);
    let unended = store.abs(unended);
    assert_eq!(
        Writes::decode(&store, unended).unwrap_err().found,
        Found::Binders { expected: 1, found: 0 }
    );
    let other = parse("λ (λ 0) (λ 0)", &mut store);
    assert_eq!(Writes::decode(&store, other).unwrap_err().found, Found::Body);
}

/// A program of one write, to the only pixel of a display of one.
fn writes_of_one() -> Vec<Write> {
    let only = Path::to(0, 1).unwrap();
    vec![Write { column: only.clone(), row: only, shade: Shade::full(size(2)) }]
}

#[test]
fn a_run_makes_every_write_of_its_program_in_order() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let run_component = components.display.grid.run();
    let size = size(2);
    let shape = Shape { columns: 5, rows: 4 };
    let canvas = varied(size, shape);
    let writes = diagonal_program(size, shape);
    let store = library.store_mut();
    let display = Display::encode(&canvas, store);
    let program = Writes::encode(&writes, store);
    let term = run_component.term().apply(display, store).apply(program, store).term();
    let normal = library.normalize(term, FUEL).unwrap();
    let expected = run(canvas, &writes).unwrap();
    assert_eq!(Display::decode(library.store(), normal.term), Ok(expected));
    // A write off the display has no meaning, wherever it is in the program.
    let mut off = writes.clone();
    off.insert(1, Write { row: Path::to(7, 8).unwrap(), ..writes[0].clone() });
    assert_eq!(run(varied(size, shape), &off), None);
}

#[test]
fn in_applicative_order_the_display_is_whole_between_writes() {
    let StandardLibrary { mut library, components } = StandardLibrary::new();
    let run_component = components.display.grid.run();
    let size = size(2);
    let shape = Shape { columns: 5, rows: 4 };
    let canvas = varied(size, shape);
    let writes = diagonal_program(size, shape);
    let store = library.store_mut();
    let display = Display::encode(&canvas, store);
    let program = Writes::encode(&writes, store);
    let term = run_component.term().apply(display, store).apply(program, store).term();
    let linked = library.link(term).term;
    // Before every write: the display as it is then, applied to the
    // selectors of the write and to the rest of the program; after the
    // last, the display alone.
    let store = library.store_mut();
    let mut wholes = Vec::with_capacity(writes.len() + 1);
    let mut now = canvas;
    for done in 0..=writes.len() {
        let display = Display::encode(&now, store).term();
        match writes.get(done) {
            Some(write) => {
                let (first, second) = super::program::write_selectors(store, write, 1);
                let rest = super::program::program(store, &writes[done + 1..]);
                wholes.push(store.app_many(display, [first, second, rest]));
                now = written(now, &write.column, &write.row, write.shade).unwrap();
            }
            None => wholes.push(display),
        }
    }
    let mut stepper = Stepper::new(Strategy::ApplicativeOrder);
    let mut term = linked;
    let mut seen = 0;
    loop {
        if wholes.get(seen) == Some(&term) {
            seen += 1;
        }
        match stepper.step(store, term).unwrap() {
            Some(step) => term = step.term,
            None => break,
        }
    }
    assert_eq!(seen, wholes.len(), "the display was whole before the first {seen} writes only");
}

/// Whether the picture lights the pixel at `column` and `row`.
fn lit_at(picture: &Bitmap, column: u32, row: u32) -> bool {
    picture
        .get(PictureColumn::new(column), PictureRow::new(row))
        .is_some_and(lambda_diagram::Pixel::is_lit)
}

/// The first row of every cell of a display's picture: four rows above the
/// pixels' own binders, the lowest of the lines that run across a pixel.
fn cell_top(picture: &Bitmap, size: PixelSize) -> u32 {
    let first = 8;
    let across = |row: u32| (first..first + size.side()).all(|column| lit_at(picture, column, row));
    let mut binder = (0..picture.dimensions().height.get()).find(|&row| across(row)).unwrap();
    while across(binder + 2) {
        binder += 2;
    }
    binder - 4
}

/// The lit pixels of every box of `side` in the cell of the pixel at
/// `position`, the square of `4P` pixels a side from its selector.
fn box_counts(
    picture: &Bitmap,
    size: PixelSize,
    shape: Shape,
    position: Position,
    side: u32,
) -> Vec<u32> {
    let cell = 4 * size.pitch().0;
    let top = cell_top(picture, size);
    let left = 4
        * (u64::from(position.row) * row_slots(size, shape)
            + 1
            + u64::from(position.column) * u64::from(size.pitch().0));
    let left = u32::try_from(left).unwrap();
    let mut counts = Vec::new();
    for box_row in 0..cell / side {
        for box_column in 0..cell / side {
            let count = (0..side)
                .flat_map(|dy| (0..side).map(move |dx| (dx, dy)))
                .filter(|&(dx, dy)| {
                    lit_at(picture, left + box_column * side + dx, top + box_row * side + dy)
                })
                .count();
            counts.push(u32::try_from(count).unwrap());
        }
    }
    counts
}

#[test]
fn binary_pixels_keep_their_contrast_in_boxes_of_every_size() {
    let mut table = String::new();
    for k in [4, 8, 16] {
        let binary = Binary::new(size(k));
        let shape = Shape { columns: 2, rows: 2 };
        let (on, off) = (binary.on(), binary.off());
        let canvas = Canvas::new(shape, vec![on, off, off, on]).unwrap();
        let mut store = TermStore::new();
        let term = Display::encode(&canvas, &mut store).term();
        let picture = draw(&store, term).unwrap();
        let cell = 4 * binary.size().pitch().0;
        let mut boxes = String::new();
        for side in [cell / 4, cell / 2, cell] {
            let area = f64::from(side * side);
            let counts = |cells: [(u32, u32); 2]| {
                cells
                    .into_iter()
                    .flat_map(|(column, row)| {
                        box_counts(&picture, binary.size(), shape, Position { column, row }, side)
                    })
                    .map(|count| f64::from(count) / area)
                    .collect::<Vec<f64>>()
            };
            let black = counts([(1, 0), (0, 1)]);
            let white = counts([(0, 0), (1, 1)]);
            let darkest_white = white.iter().copied().fold(f64::MAX, f64::min);
            let lightest_black = black.iter().copied().fold(f64::MIN, f64::max);
            // A box as large as a cell, or half of one from size 8, tells
            // the two apart wherever it is.
            if side == cell || (side == cell / 2 && k >= 8) {
                assert!(lightest_black < darkest_white, "k = {k}, boxes of {side}");
            }
            if side == cell {
                let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
                table.push_str(&format!(
                    "k = {k:2}: black {:.4}, white {:.4}, {:4.1} times;",
                    mean(&black),
                    mean(&white),
                    mean(&white) / mean(&black)
                ));
            }
            boxes.push_str(&format!(" {side}: {lightest_black:.3} | {darkest_white:.3};"));
        }
        table.push_str(&format!(" lightest black box | darkest white box:{boxes}\n"));
    }
    let pinned = "\
k =  4: black 0.1145, white 0.5129,  4.5 times; lightest black box | darkest white box: 24: 0.323 | 0.253; 48: 0.168 | 0.432; 96: 0.119 | 0.508;\n\
k =  8: black 0.0391, white 0.5805, 14.8 times; lightest black box | darkest white box: 80: 0.123 | 0.472; 160: 0.060 | 0.544; 320: 0.041 | 0.579;\n\
k = 16: black 0.0118, white 0.6110, 51.8 times; lightest black box | darkest white box: 288: 0.038 | 0.575; 576: 0.018 | 0.599; 1152: 0.012 | 0.611;\n";
    assert_eq!(table, pinned, "\n{table}");
}

/// The table of the default gradient averaged in boxes: for every box side
/// that divides a cell, the mean of each level and, in parentheses, how far
/// its lightest box is from its darkest.
///
/// Every level is a square of 2 × 2 cells of a display two rows high, and a
/// cell is the square of `4P` pixels a side from a pixel's selector, four
/// rows above its own binder: the pitch of the display in both directions.
///
/// With `inside`, only the boxes that hold neither the first nor the last
/// row of a cell: away from the pixels' heads and feet.
fn box_means(
    picture: &Bitmap,
    gradient: Gradient,
    shape: Shape,
    sides: &[u32],
    inside: bool,
) -> String {
    let size = gradient.size();
    let cell = 4 * size.pitch().0;
    let lit = |column: u32, row: u32| {
        picture
            .get(PictureColumn::new(column), PictureRow::new(row))
            .is_some_and(lambda_diagram::Pixel::is_lit)
    };
    let top = cell_top(picture, size);
    // A point of the picture of the levels side by side, a level a square.
    let at = |x: u32, y: u32| {
        let (row, down) = (y / cell, y % cell);
        let start = 4 * (u64::from(row) * row_slots(size, shape) + 1);
        lit(u32::try_from(start).unwrap() + x, top + down)
    };
    let span = 2 * cell;
    let mut table = String::new();
    for &side in sides {
        table.push_str(&format!("s = {side:3}  "));
        for level in 0..gradient.levels() {
            let mut counts = Vec::new();
            for box_row in 0..span / side {
                let (first_row, last_row) = (box_row * side, box_row * side + side - 1);
                if inside && (first_row % cell == 0 || last_row % cell == cell - 1) {
                    continue;
                }
                for box_column in 0..span / side {
                    let count = (0..side)
                        .flat_map(|dy| (0..side).map(move |dx| (dx, dy)))
                        .filter(|&(dx, dy)| {
                            at(level * span + box_column * side + dx, box_row * side + dy)
                        })
                        .count();
                    counts.push(count as f64);
                }
            }
            let area = f64::from(side * side);
            let mean = counts.iter().sum::<f64>() / counts.len() as f64 / area;
            let spread = (counts.iter().copied().fold(f64::MIN, f64::max)
                - counts.iter().copied().fold(f64::MAX, f64::min))
                / area;
            table.push_str(&format!(" {mean:.3} ({spread:.3})"));
        }
        table.push('\n');
    }
    table
}

#[test]
fn the_default_gradient_rises_evenly_at_every_box_size() {
    let gradient = Gradient::DEFAULT;
    let levels = gradient.levels();
    let shape = Shape { columns: 2 * levels, rows: 2 };
    let shades = gradient.shades();
    let canvas = Canvas::new(
        shape,
        (0..shape.pixels())
            .map(|index| shades[(index % u64::from(shape.columns) / 2) as usize])
            .collect(),
    )
    .unwrap();
    let mut store = TermStore::new();
    let term = Display::encode(&canvas, &mut store).term();
    let picture = draw(&store, term).unwrap();
    assert_eq!(read(&picture, gradient.size(), shape), Ok(canvas));
    // Every box side lands on the same means, each level about a twentieth
    // above the one before, a little less where the pixels' borders dilute
    // the texture; the spread comes from the boxes that hold a pixel's head
    // or foot, and shrinks as the boxes grow.
    let table = box_means(&picture, gradient, shape, &[40, 80, 160, 320], false);
    let pinned = "\
s =  40   0.072 (0.144) 0.117 (0.113) 0.161 (0.130) 0.208 (0.141) 0.252 (0.147) 0.296 (0.159) 0.344 (0.165) 0.389 (0.176) 0.432 (0.193)\n\
s =  80   0.072 (0.068) 0.117 (0.053) 0.161 (0.061) 0.208 (0.068) 0.252 (0.072) 0.296 (0.077) 0.344 (0.082) 0.389 (0.087) 0.432 (0.096)\n\
s = 160   0.072 (0.030) 0.117 (0.023) 0.161 (0.027) 0.208 (0.030) 0.252 (0.032) 0.296 (0.035) 0.344 (0.036) 0.389 (0.039) 0.432 (0.043)\n\
s = 320   0.072 (0.000) 0.117 (0.003) 0.161 (0.000) 0.208 (0.003) 0.252 (0.000) 0.296 (0.000) 0.344 (0.003) 0.389 (0.003) 0.432 (0.000)\n";
    assert_eq!(table, pinned, "\n{table}");
    // Away from the heads and feet, every box as wide as a unit or two is
    // lit alike: the texture is even at those sides, the darkest level too.
    let inside = box_means(&picture, gradient, shape, &[40, 80], true);
    let spreads = inside.matches("(0.000)").count();
    assert_eq!(spreads, 2 * levels as usize, "\n{inside}");
}

#[test]
fn a_gradient_is_even_in_boxes_as_wide_as_its_units() {
    for units in [4, 8, 16] {
        let gradient = Gradient::new(size(8), units).unwrap();
        let levels = gradient.levels();
        let shape = Shape { columns: 2 * levels, rows: 2 };
        let shades = gradient.shades();
        let canvas = Canvas::new(
            shape,
            (0..shape.pixels())
                .map(|index| shades[(index % u64::from(shape.columns) / 2) as usize])
                .collect(),
        )
        .unwrap();
        let mut store = TermStore::new();
        let term = Display::encode(&canvas, &mut store).term();
        let picture = draw(&store, term).unwrap();
        let unit_width = 4 * gradient.unit();
        for side in [40, 80] {
            // Away from the heads and feet, the levels whose boxes are all
            // lit alike.
            let inside = box_means(&picture, gradient, shape, &[side], true);
            let even = inside.matches("(0.000)").count();
            // A box as wide as a unit, or a multiple, holds a whole number
            // of them wherever it lies; the darkest level's long unit is even
            // in boxes of half of it too.
            if side % unit_width == 0 {
                assert_eq!(even, levels as usize, "{units} units, boxes of {side}:\n{inside}");
            } else {
                assert!(even < levels as usize, "{units} units, boxes of {side}:\n{inside}");
            }
        }
    }
}

#[test]
fn a_screen_puts_every_pixel_s_cell_where_the_display_has_it() {
    for (k, shape) in [
        (2, Shape { columns: 3, rows: 2 }),
        (4, Shape { columns: 2, rows: 3 }),
        (8, Shape { columns: 1, rows: 1 }),
        (4, Shape { columns: 5, rows: 1 }),
    ] {
        let binary = Binary::new(size(k));
        let shades = (0..shape.pixels())
            .map(|pixel| if pixel % 3 == 0 { binary.on() } else { binary.off() })
            .collect();
        let canvas = Canvas::new(shape, shades).unwrap();
        let mut store = TermStore::new();
        let term = Display::encode(&canvas, &mut store).term();
        let picture = draw(&store, term).unwrap();
        let screen = screen(&picture, binary.size(), shape, PixelLimit::DEFAULT).unwrap();
        let cell = cell_side(binary.size());
        assert_eq!(Some(screen.dimensions()), screen_dimensions(binary.size(), shape));
        for row in 0..shape.rows {
            for column in 0..shape.columns {
                let position = Position { column, row };
                // The same square as the one found by looking for the
                // lowest line across a pixel.
                let expected = box_counts(&picture, binary.size(), shape, position, cell);
                let found = (0..cell)
                    .flat_map(|y| (0..cell).map(move |x| (x, y)))
                    .filter(|&(x, y)| lit_at(&screen, column * cell + x, row * cell + y))
                    .count();
                assert_eq!(vec![u32::try_from(found).unwrap()], expected, "k = {k}, {position}");
            }
        }
    }
}

#[test]
fn every_cell_begins_in_the_picture_where_the_screen_cuts_it_from() {
    for (k, columns, rows) in [(2, 1, 1), (2, 3, 2), (3, 5, 3), (4, 2, 5), (2, 9, 4)] {
        let shape = Shape { columns, rows };
        let binary = Binary::new(size(k));
        let shades = (0..shape.pixels())
            .map(|pixel| if pixel % 3 == 1 { binary.off() } else { binary.on() })
            .collect();
        let canvas = Canvas::new(shape, shades).unwrap();
        let mut store = TermStore::new();
        let term = Display::encode(&canvas, &mut store).term();
        let picture = draw(&store, term).unwrap();
        let screen = screen(&picture, binary.size(), shape, PixelLimit::DEFAULT).unwrap();
        let side = cell_side(binary.size());
        let origin = |column, row| cell_origin(binary.size(), shape, Position { column, row });
        let first = origin(0, 0).unwrap();
        for row in 0..rows {
            let mut shows = false;
            for column in 0..columns {
                let begins = origin(column, row).unwrap();
                assert_eq!(begins.row, first.row, "every cell begins on one row");
                for y in 0..side {
                    for x in 0..side {
                        let shown = lit_at(&screen, column * side + x, row * side + y);
                        let drawn = lit_at(&picture, begins.column.get() + x, begins.row.get() + y);
                        assert_eq!(
                            shown, drawn,
                            "k = {k}, {shape}, ({column}, {row}) at ({x}, {y})"
                        );
                        shows |= shown;
                    }
                }
            }
            assert!(shows, "k = {k}, {shape}: row {row} of the screen shows a lit pixel");
        }
        // The last cell ends at the picture's right edge.
        let last = origin(columns - 1, rows - 1).unwrap();
        assert_eq!(picture.dimensions().width.get(), last.column.get() + side - 1);
    }
}

#[test]
fn a_cell_past_the_columns_a_picture_can_have_has_no_origin() {
    let (size, shape) = (size(2), Shape { columns: 1 << 20, rows: 1 << 12 });
    assert!(cell_origin(size, shape, Position { column: 0, row: 0 }).is_some());
    let last = Position { column: shape.columns - 1, row: shape.rows - 1 };
    assert_eq!(cell_origin(size, shape, last), None);
}

#[test]
#[should_panic(expected = "is not a pixel of a display of")]
fn a_cell_origin_is_asked_only_of_a_pixel_of_the_display() {
    let shape = Shape { columns: 3, rows: 2 };
    let _ = cell_origin(size(2), shape, Position { column: 3, row: 0 });
}

#[test]
fn a_screen_is_cut_only_from_a_display_s_picture_and_within_its_limit() {
    let binary = Binary::new(size(4));
    let shape = Shape { columns: 2, rows: 2 };
    let canvas = Canvas::new(shape, vec![binary.on(); 4]).unwrap();
    let mut store = TermStore::new();
    let term = Display::encode(&canvas, &mut store).term();
    let picture = draw(&store, term).unwrap();
    let wider = Shape { columns: 3, rows: 2 };
    assert!(matches!(
        screen(&picture, binary.size(), wider, PixelLimit::DEFAULT),
        Err(ScreenError::Picture(ReadError::Width { .. }))
    ));
    let pixels = u64::from(cell_side(binary.size())).pow(2) * 4;
    assert!(matches!(
        screen(&picture, binary.size(), shape, PixelLimit::pixels(pixels - 1)),
        Err(ScreenError::Pixels(BitmapError::TooManyPixels { .. }))
    ));
    assert!(screen(&picture, binary.size(), shape, PixelLimit::pixels(pixels)).is_ok());
}

#[test]
fn a_box_average_is_the_share_of_each_box_lit_and_leaves_out_what_is_past_the_last_box() {
    // Five by three pixels in boxes of two: two boxes by one, the last
    // column and row left out. The first box has three of four lit, the
    // second one, and the pixels left out are all lit.
    let dimensions = Dimensions::new(Width::new(5), Height::new(3));
    let mut bitmap = Bitmap::new(dimensions, PixelLimit::DEFAULT).unwrap();
    let lit = [(0, 0), (1, 0), (0, 1), (3, 1), (4, 0), (4, 1), (4, 2), (0, 2), (1, 2), (2, 2)];
    for (column, row) in lit {
        bitmap.set(PictureColumn::new(column), PictureRow::new(row), Dot::Lit);
    }
    let two = std::num::NonZeroU32::new(2).unwrap();
    let greys = box_average(&bitmap, two, PixelLimit::DEFAULT).unwrap();
    assert_eq!(greys.dimensions(), Dimensions::new(Width::new(2), Height::new(1)));
    let levels: Vec<u8> = (0..2)
        .map(|x| greys.get(PictureColumn::new(x), PictureRow::new(0)).unwrap().get())
        .collect();
    assert_eq!(levels, [191, 64]);
    assert!(matches!(
        box_average(&bitmap, two, PixelLimit::pixels(1)),
        Err(ScreenError::Greys(lambda_diagram::FrameError::TooManyPixels { .. }))
    ));
    assert!(box_average(&bitmap, two, PixelLimit::pixels(2)).is_ok());
}
