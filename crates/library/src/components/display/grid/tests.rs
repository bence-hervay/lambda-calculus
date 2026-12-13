use lambda_diagram::{
    Bitmap, Column, Dimensions, Height, Pixel as Dot, PixelLimit, Row, Width, draw,
};
use lambda_term::TermStore;

use super::read::{row_slots, texture_bands};
use super::*;
use crate::components::display::pixel::PixelSize;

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
    let stem = Column::new(4 * (first + 3) + 1);
    let position = Position { column: 1, row: 0 };
    let mut uneven = picture.clone();
    uneven.set(stem, Row::new(2 * bands.end() - 1), Dot::Lit);
    assert_eq!(read(&uneven, size, shape), Err(ReadError::Uneven { position, band: *bands.end() }));
    let mut unknown = picture;
    for band in bands {
        unknown.set(stem, Row::new(2 * band - 1), Dot::Lit);
    }
    assert_eq!(read(&unknown, size, shape), Err(ReadError::Unknown { position }));
    assert_eq!(ReadError::Unknown { position }.to_string(), "the pixel at (1, 0) shows no shade");
}
