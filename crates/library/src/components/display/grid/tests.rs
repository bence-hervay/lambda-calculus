use lambda_diagram::{
    Bitmap, Column as PictureColumn, Dimensions, Height, Pixel as Dot, PixelLimit,
    Row as PictureRow, Width, draw,
};
use lambda_reduce::{Stepper, Strategy};
use lambda_term::{Node, TermStore};

use super::read::{row_slots, texture_bands};
use super::*;
use crate::StandardLibrary;
use crate::components::display::pixel::PixelSize;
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
fn a_pixel_that_does_not_reach_the_root_is_refused() {
    let mut store = TermStore::new();
    let shade = Shade::empty(size(2));
    // A one-pixel display whose pixel was built for a display of another shape.
    let pixel = pixel::term::pixel(&mut store, shade, 3);
    let cell = trie_term(&mut store, &[pixel]);
    let rows = trie_term(&mut store, &[cell]);
    let term = store.abs(rows);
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
    let depth = pixel_depth(Shape { columns: 2, rows: 2 });
    let pixel = pixel::term::pixel(&mut store, shade, depth);
    let long = trie_term(&mut store, &[pixel, pixel]);
    let short = trie_term(&mut store, &[pixel]);
    let rows = trie_term(&mut store, &[long, short]);
    let term = store.abs(rows);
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
    // The lens of the only cell of a trie of one, and the same with the
    // cell under a binder, which no trie of a single cell has.
    let only = parse("λ λ 0 (λ λ λ 0 (4 (1 2))) (λ 0)", &mut store);
    assert_eq!(Column::decode(&store, only), Ok(Path::to(0, 1).unwrap()));
    let wrapped = parse("λ λ 0 (λ λ λ 0 (λ 5 (2 3 0))) (λ 0)", &mut store);
    assert_eq!(Column::decode(&store, wrapped).unwrap_err().found, Found::Body);
    // A cell given to the wrong function, a selector that goes on without
    // waiting for the next, and no selector at all.
    let other = parse("λ λ 0 (λ λ λ 0 (3 (1 2))) (λ 0)", &mut store);
    assert_eq!(Row::decode(&store, other).unwrap_err().found, Found::Body);
    let eager = parse("λ λ 0 (λ λ 0 (3 1)) (λ 0)", &mut store);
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
    // One binder, a write with one selector of two, and another head.
    let short = parse("λ 0", &mut store);
    assert_eq!(
        Writes::decode(&store, short).unwrap_err().found,
        Found::Binders { expected: 2, found: 1 }
    );
    let half = parse("λ λ 0 (λ 0)", &mut store);
    assert_eq!(Writes::decode(&store, half).unwrap_err().found, Found::Body);
    let other = parse("λ λ 1", &mut store);
    assert_eq!(Writes::decode(&store, other).unwrap_err().found, Found::Body);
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
    // Before every write, and after the last: the root node of the display
    // as it is then, applied to the selectors of the writes still to come.
    let store = library.store_mut();
    let mut wholes = Vec::with_capacity(writes.len() + 1);
    let mut now = canvas;
    for done in 0..=writes.len() {
        let display = Display::encode(&now, store).term();
        let Node::Abs(root) = store.node(display) else { panic!("a display is under its root") };
        let rest = super::program::selectors(store, &writes[done..], 1);
        let body = store.app_many(root, rest);
        wholes.push(store.abs(body));
        if let Some(write) = writes.get(done) {
            now = written(now, &write.column, &write.row, write.shade).unwrap();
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
