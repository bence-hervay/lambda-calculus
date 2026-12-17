use lambda_diagram::{Bitmap, Column, Row, draw};
use lambda_term::analysis::measure;
use lambda_term::{Index, TermStore};

use super::*;

fn size(k: u32) -> PixelSize {
    PixelSize::new(k).unwrap()
}

/// The pixel of `shade` as it stands in a display, its `d` free.
fn drawn(store: &mut TermStore, shade: Shade) -> Bitmap {
    let pixel = term::pixel(store, shade);
    draw(store, pixel).unwrap()
}

fn lit(bitmap: &Bitmap, column: u32, row: u32) -> bool {
    bitmap.get(Column::new(column), Row::new(row)).is_some_and(lambda_diagram::Pixel::is_lit)
}

/// The slots a band shows, from column `first`, read as [`Slot::lit`] draws them.
fn slots_in_band(bitmap: &Bitmap, band: u32, first: u32, count: u32) -> Vec<Slot> {
    let (upper, lower) = (2 * band - 1, 2 * band);
    (0..count)
        .map(|slot| {
            let column = first + 4 * slot;
            let stem = lit(bitmap, column + 1, upper);
            let lined = lit(bitmap, column, lower) && lit(bitmap, column + 2, lower);
            let gap = lit(bitmap, column + 3, lower);
            match (lined, stem, gap) {
                (true, true, true) => Slot::LinedStem,
                (true, true, false) => Slot::Bar,
                (true, false, _) => Slot::Lined,
                (false, true, _) => Slot::Stem,
                (false, false, _) => Slot::Dark,
            }
        })
        .collect()
}

#[test]
fn a_size_outside_the_range_is_refused() {
    assert_eq!(PixelSize::new(1), Err(PixelSizeOutOfRange { requested: 1 }));
    assert_eq!(PixelSize::new(65), Err(PixelSizeOutOfRange { requested: 65 }));
    assert_eq!(PixelSize::new(PixelSize::MIN).map(PixelSize::k), Ok(2));
    assert_eq!(PixelSize::new(PixelSize::MAX).map(PixelSize::k), Ok(64));
    assert_eq!(
        PixelSize::new(0).unwrap_err().to_string(),
        "a pixel of size 0 was asked for; the size is from 2 to 64"
    );
}

#[test]
fn every_size_leaves_its_blocks_room_above_the_keeper() {
    for size in PixelSize::all() {
        assert!(size.margin() < size.keeper_depth(), "{size}");
        assert!(size.texture_bands().count() >= 2, "{size}");
    }
    let margins: Vec<u32> = (2..=8).map(|k| size(k).margin()).collect();
    assert_eq!(margins, [1, 3, 4, 5, 6, 6, 7]);
}

#[test]
fn a_shade_that_does_not_fit_is_refused() {
    let size = size(4);
    assert_eq!(Shade::new(size, 0, 0, 0), Err(ShadeError::NoMarks));
    assert_eq!(Shade::new(size, 9, 0, 0), Err(ShadeError::TooManyMarks { marks: 9, most: 8 }));
    assert_eq!(Shade::new(size, 2, 19, 0), Err(ShadeError::TooManyLined { lined: 19, most: 18 }));
    assert_eq!(Shade::new(size, 1, 4, 5), Err(ShadeError::TooManyStems { stems: 5, most: 4 }));
    assert_eq!(
        Shade::new(size, 2, 19, 0).unwrap_err().to_string(),
        "19 lined slots were asked for; the marks leave 18"
    );
}

#[test]
fn every_shade_of_a_size_has_one_footprint() {
    for k in 2..=6 {
        let size = size(k);
        let mut store = TermStore::new();
        for shade in size.ladder() {
            let bitmap = drawn(&mut store, shade);
            let dimensions = bitmap.dimensions();
            assert_eq!(
                (dimensions.width.get(), dimensions.height.get()),
                (size.side(), size.side()),
                "{size}: {shade}"
            );
        }
    }
}

#[test]
fn the_texture_bands_show_the_pattern_and_light_what_the_law_says() {
    for k in 2..=6 {
        let size = size(k);
        let mut store = TermStore::new();
        for shade in size.ladder() {
            let bitmap = drawn(&mut store, shade);
            let pattern = shade.pattern();
            // The pixel's own slots: all but the selector's.
            let own = &pattern[1..];
            for band in size.texture_bands() {
                assert_eq!(
                    slots_in_band(&bitmap, band, 0, size.slots().0),
                    own,
                    "{size}: {shade}, band {band}"
                );
                let lit = (0..size.side())
                    .flat_map(|column| [2 * band - 1, 2 * band].map(|row| (column, row)))
                    .filter(|&(column, row)| lit(&bitmap, column, row))
                    .count();
                // The selector's stem is the grid's: two pixels of the band.
                assert_eq!(lit as u64 + 2, shade.texture().lit, "{size}: {shade}, band {band}");
            }
        }
    }
}

#[test]
fn the_texture_laws_hold_at_every_size() {
    for size in PixelSize::all() {
        let pitch = u64::from(size.pitch().0);
        let lined = Shade::new(size, 1, size.pitch().0 - 3, 0).unwrap();
        assert_eq!(Shade::empty(size).texture(), Density { lit: 8, area: 8 * pitch });
        assert_eq!(lined.texture(), Density { lit: 4 * pitch - 4, area: 8 * pitch });
        assert_eq!(Shade::full(size).texture(), Density { lit: 5 * pitch - 7, area: 8 * pitch });
        // Never as dense as five eighths.
        assert!(8 * Shade::full(size).texture().lit < 5 * Shade::full(size).texture().area);
    }
}

#[test]
fn the_ladder_goes_evenly_from_empty_to_full() {
    for k in 2..=8 {
        let size = size(k);
        let ladder = size.ladder();
        assert_eq!(ladder.first(), Some(&Shade::empty(size)));
        assert_eq!(ladder.last(), Some(&Shade::full(size)));
        assert!(ladder.windows(2).all(|pair| pair[0].texture().lit <= pair[1].texture().lit));
        for shade in ladder {
            let pattern = shade.pattern();
            assert_eq!(pattern.len(), size.pitch().0 as usize);
            let units = shade.units();
            // Every unit is as long as the pitch shared among the marks, and
            // has as many lined slots as its share of them, to within a slot.
            let pitch = u64::from(size.pitch().0);
            let marks = u64::from(shade.marks());
            let free = pitch - 3 * marks;
            for unit in &units {
                let length = 3 + u64::from(unit.dark) + unit.stems.len() as u64;
                assert!((length * marks).abs_diff(pitch) < marks, "{shade}");
                let own = u64::from(unit.dark) + unit.stems.len() as u64;
                let lined = unit.stems.len() as u64;
                assert!((lined * free).abs_diff(u64::from(shade.lined()) * own) <= free, "{shade}");
            }
        }
    }
    assert_eq!(size(4).ladder().len(), 50);
}

/// The whole pixel, borders included, at the four shades the module's
/// documentation names, with its size as a term.
/// A whole pixel's lit pixels, and its closed term's nodes and bits.
type Whole = (u64, u64, u64);

#[test]
fn whole_pixels_light_and_take_what_is_pinned() {
    let pinned: [(u32, [Whole; 4]); 4] = [
        (2, [(166, 25, 61), (192, 29, 73), (280, 24, 58), (310, 24, 88)]),
        (3, [(399, 53, 131), (947, 123, 341), (1259, 52, 128), (1475, 52, 344)]),
        (4, [(726, 89, 221), (2652, 332, 950), (3662, 88, 218), (4397, 88, 953)]),
        (5, [(1095, 133, 331), (5579, 691, 2005), (8241, 132, 328), (10033, 132, 2120)]),
    ];
    let mut found = Vec::new();
    for (k, _) in pinned {
        let size = size(k);
        let mut store = TermStore::new();
        let pitch = size.pitch().0;
        let shades = [
            Shade::empty(size),
            Shade::new(size, pitch / 3, 0, 0).unwrap(),
            Shade::new(size, 1, pitch - 3, 0).unwrap(),
            Shade::full(size),
        ];
        let row = shades.map(|shade| {
            let bitmap = drawn(&mut store, shade);
            let closed = Pixel::encode(&shade, &mut store).term();
            let nodes = measure(&store, closed).tree_nodes;
            let bits = lambda_syntax::blc::encoded_length(&store, closed);
            (bitmap.lit_pixel_count(), nodes, bits)
        });
        found.push((k, row));
    }
    assert_eq!(found, pinned);
}

#[test]
fn every_shade_decodes_from_its_term_and_nothing_else_does() {
    let mut store = TermStore::new();
    for k in 2..=4 {
        for shade in size(k).ladder() {
            let term = Pixel::encode(&shade, &mut store);
            assert_eq!(term.decode(&store), Ok(shade));
        }
    }
    // The empty pixel of size 2 with its keeper one binder short.
    let shade = Shade::empty(size(2));
    let canonical = Pixel::encode(&shade, &mut store).term();
    let short = {
        let pixel = term::pixel(&mut store, shade);
        let lambda_term::Node::Abs(body) = store.node(pixel) else { unreachable!() };
        let lambda_term::Node::App(head, keeper) = store.node(body) else { unreachable!() };
        let lambda_term::Node::Abs(inner) = store.node(keeper) else { unreachable!() };
        let body = store.app(head, inner);
        let pixel = store.abs(body);
        store.abs(pixel)
    };
    assert_ne!(short, canonical);
    assert!(Pixel::decode(&store, short).is_err());
    // A redex is not a pixel.
    let identity = {
        let variable = store.var(Index::ZERO);
        store.abs(variable)
    };
    let redex = store.app(identity, canonical);
    assert!(Pixel::decode(&store, redex).is_err());
    assert_eq!(
        Pixel::decode(&store, identity).unwrap_err().to_string(),
        "expected a value of type `Pixel`, found a body of a different form"
    );
}

#[test]
fn a_gradient_that_would_not_repeat_across_pixels_is_refused() {
    assert_eq!(Gradient::new(size(8), 0), Err(GradientError::NoUnits));
    assert_eq!(
        Gradient::new(size(8), 27),
        Err(GradientError::TooManyUnits { units: 27, most: 26 })
    );
    assert_eq!(
        Gradient::new(size(8), 6),
        Err(GradientError::UnitsDoNotDivide { units: 6, pitch: 80 })
    );
    assert_eq!(Gradient::new(size(8), 8), Ok(Gradient::DEFAULT));
    assert_eq!(Gradient::DEFAULT.unit(), 10);
    assert_eq!(Gradient::DEFAULT.shade(Gradient::DEFAULT.levels()), None);
}

#[test]
fn a_gradient_goes_up_in_equal_steps_of_one_texture_a_unit() {
    for k in 2..=12 {
        let size = size(k);
        let pitch = size.pitch().0;
        for units in (1..=pitch / 3).filter(|units| pitch.is_multiple_of(*units)) {
            let gradient = Gradient::new(size, units).unwrap();
            let unit = gradient.unit();
            assert_eq!(unit * units, pitch);
            let shades = gradient.shades();
            // The first step, a unit twice as long, where a pixel has an
            // even number of units.
            let first = if units % 2 == 0 { 1 } else { 2 };
            assert_eq!(shades.len() as u32, unit - first, "{gradient}");
            for (step, shade) in (first..).zip(&shades) {
                let texture = shade.texture();
                assert_eq!(
                    2 * u64::from(unit) * texture.lit,
                    u64::from(step) * texture.area,
                    "{gradient}, step {step}"
                );
                let expected = if step == 1 {
                    format!("ee{}b", "f".repeat((2 * unit - 3) as usize))
                        .repeat((pitch / unit / 2) as usize)
                } else {
                    let dark = "f".repeat((unit - 1 - step) as usize);
                    let lined = "c".repeat((step - 2) as usize);
                    format!("ee{dark}{lined}b").repeat((pitch / unit) as usize)
                };
                assert_eq!(shade.to_string(), expected, "{gradient}, step {step}");
            }
        }
    }
}

#[test]
fn the_default_gradient_is_drawn_as_its_patterns_say() {
    let gradient = Gradient::DEFAULT;
    let size = gradient.size();
    let mut store = TermStore::new();
    let mut lit_before = 0;
    for shade in gradient.shades() {
        let bitmap = drawn(&mut store, shade);
        let dimensions = bitmap.dimensions();
        assert_eq!((dimensions.width.get(), dimensions.height.get()), (size.side(), size.side()));
        let own = &shade.pattern()[1..];
        for band in size.texture_bands() {
            assert_eq!(slots_in_band(&bitmap, band, 0, size.slots().0), own, "{shade}");
        }
        assert!(bitmap.lit_pixel_count() > lit_before, "{shade}");
        lit_before = bitmap.lit_pixel_count();
    }
}
