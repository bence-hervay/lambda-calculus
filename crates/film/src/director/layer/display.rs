//! A display's diagram on a layer: its blocks laid on whole pixels, the
//! ground it stands on, the pixels it lights and the colours of a page's
//! newest text.

use lambda_library::Encoding;
use lambda_library::components::display::grid::Display;
use lambda_library::components::display::pixel::Binary;
use lambda_term::{TermId, TermStore};

use crate::colour::Rgb;
use crate::motion::Mapping;
use crate::picture::PictureBox;
use crate::raster::{Accumulator, PixelBox};
use crate::source::{BlockPlace, Blocks, PageNumber, Ribbon};
use crate::storyboard::{Ground, Layer, Newest};
use crate::time::{Easing, FrameRate, Seconds, progress};

/// Where on a layer the edge of a block `at` pixels of the picture along
/// an axis lies, the view starting at `start` and showing `scale` pixels of
/// the layer to one of the picture: on a whole pixel, if the blocks are
/// `whole`, a pixel of the layer or larger, so that every pixel shows
/// exactly one block's light and none a mix of two, each edge shared by
/// the blocks either side of it; where it falls, for blocks smaller than a
/// pixel, which share pixels.
fn block_edge(at: f64, (start, scale): (f64, f64), whole: bool) -> f64 {
    let edge = (at - start) * scale;
    if whole { edge.round() } else { edge }
}

/// Whether the blocks of `blocks` are a pixel of the layer or larger in
/// the picture that `mapping` maps, and so laid on whole pixels.
fn whole_blocks(blocks: &Blocks, mapping: Mapping) -> bool {
    f64::from(blocks.side) * mapping.across.min(mapping.down) >= 1.0
}

/// The box on the layer that the whole diagram of a display covers, its
/// blocks laid by [`lay_blocks`] with the grid's top left at `origin` in
/// the picture that `mapping` maps: its edges where its outermost blocks'
/// lie.
pub(super) fn diagram_box(blocks: &Blocks, (mapping, origin): (Mapping, (f64, f64))) -> PictureBox {
    let whole = whole_blocks(blocks, mapping);
    let (left, top, right, bottom) = blocks.bounds;
    let across = |at: f64| block_edge(origin.0 + at, (mapping.left, mapping.across), whole);
    let down = |at: f64| block_edge(origin.1 + at, (mapping.top, mapping.down), whole);
    PictureBox { left: across(left), top: down(top), right: across(right), bottom: down(bottom) }
}

/// The pixels of a layer `size` large that it stands on, when it stands
/// on the background, `moved` of the way through its first move, from the
/// first to the last, and how strong its border is around them: its whole
/// frame, the border at full; or, on its display, those of the box the
/// display's diagram covers, `display`, cut to the frame and growing to it
/// as the layer moves, the border fading in with it.
pub(super) fn ground_pixels(
    ground: Ground,
    display: Option<PictureBox>,
    (width, height): (u32, u32),
    moved: f64,
) -> (PixelBox, f64) {
    let (width, height) = (f64::from(width), f64::from(height));
    let frame = PictureBox { left: 0.0, top: 0.0, right: width, bottom: height };
    let (ground, strength) = match (ground, display) {
        (Ground::Frame, _) | (Ground::Display, None) => (frame, 1.0),
        (Ground::Display, Some(display)) => {
            let towards = |from: f64, to: f64, most: f64| {
                let from = from.clamp(0.0, most);
                from + (to - from) * moved
            };
            let grown = PictureBox {
                left: towards(display.left, 0.0, width),
                top: towards(display.top, 0.0, height),
                right: towards(display.right, width, width),
                bottom: towards(display.bottom, height, height),
            };
            (grown, moved)
        }
    };
    let pixel = |at: f64| at.round() as i64;
    let near = (pixel(ground.left), pixel(ground.top));
    (PixelBox { near, far: (pixel(ground.right), pixel(ground.bottom)) }, strength)
}

/// Lays every block of a display's diagram over what `accumulator` holds,
/// `cover` of it: the grid's top left at `origin` in the picture that
/// `mapping` maps, each block cut to the diagram, `stretched` of the way
/// from the share of it that its lines light to the brightness its
/// calibration shows it at, and from there `contrasted` of the way to the
/// brightness full contrast shows it at, in the colour `hue` gives a block
/// of its place.
pub(super) fn lay_blocks(
    blocks: &Blocks,
    (mapping, origin): (Mapping, (f64, f64)),
    (stretched, contrasted, cover): (f64, f64, f32),
    hue: impl Fn(BlockPlace) -> Rgb,
    accumulator: &mut Accumulator,
) {
    if cover <= 0.0 {
        return;
    }
    let (layer_width, layer_height) =
        (f64::from(accumulator.width()), f64::from(accumulator.height()));
    let whole = whole_blocks(blocks, mapping);
    for (place, (left, top, right, bottom), level) in blocks.boxes() {
        let (left, right) = (
            block_edge(origin.0 + left, (mapping.left, mapping.across), whole),
            block_edge(origin.0 + right, (mapping.left, mapping.across), whole),
        );
        let (top, bottom) = (
            block_edge(origin.1 + top, (mapping.top, mapping.down), whole),
            block_edge(origin.1 + bottom, (mapping.top, mapping.down), whole),
        );
        if left >= right || top >= bottom {
            continue;
        }
        if bottom <= 0.0 || top >= layer_height || right <= 0.0 || left >= layer_width {
            continue;
        }
        let density = level.density();
        let calibrated = density + (level.calibrated() - density) * stretched;
        let shown = calibrated + (level.full() - calibrated) * contrasted;
        let colour = hue(place).scaled(shown as f32);
        accumulator.over_rectangle((left, top), (right, bottom), colour, cover);
    }
}

/// How far a display in blocks `layer` shows has risen from the contrast
/// of its calibration to full contrast at `local`, from 0 to 1: none if it
/// does not.
pub(super) fn contrasted(layer: &Layer, local: Seconds) -> f64 {
    layer
        .contrast
        .map_or(0.0, |contrast| progress(local, contrast.at, contrast.over, contrast.easing))
}

/// The colour of every page up to the one shown at frame `frame`, `shown`
/// giving the page shown at each frame of the layer: a page first shown
/// less than `newest.fades` before is in `newest.colour` fading to `plain`
/// on `easing`, and every other in `plain`. A page shown when the layer
/// appeared, at its frame 0, is not new.
pub(super) fn page_colours(
    shown: impl Fn(u32) -> PageNumber,
    frame: u32,
    (newest, plain): (Newest, Rgb),
    (rate, easing): (FrameRate, Easing),
) -> Vec<Rgb> {
    let now = shown(frame).index();
    let mut colours = vec![plain; now + 1];
    // Walking back a frame at a time, the pages shown now that were not
    // shown a frame before were first shown as many frames ago as walked.
    let mut coloured = now + 1;
    for back in 0..rate.frames_in(newest.fades) {
        let Some(before) = frame.checked_sub(back + 1) else { break };
        let earlier = shown(before).index();
        if earlier + 1 < coloured {
            let age =
                Seconds::new(f64::from(back) / f64::from(rate.get())).unwrap_or(Seconds::ZERO);
            let faded = progress(age, Seconds::ZERO, newest.fades, easing) as f32;
            for colour in &mut colours[earlier + 1..coloured] {
                *colour = newest.colour.blended(plain, faded);
            }
            coloured = earlier + 1;
        }
        if coloured <= 1 {
            break;
        }
    }
    colours
}

/// Which pixels are lit, row after row, of the display `term` is, drawn as
/// `ribbon` says with pixels lit or not; `None` if it is not one.
pub(super) fn lit_pixels(store: &TermStore, term: TermId, ribbon: Ribbon) -> Option<Vec<bool>> {
    let canvas = Display::decode(store, term).ok()?;
    if canvas.shape() != ribbon.shape || canvas.size() != ribbon.size {
        return None;
    }
    let off = Binary::new(ribbon.size).off();
    Some(canvas.shades().iter().map(|&shade| shade != off).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(left: f64, top: f64, right: f64, bottom: f64) -> PictureBox {
        PictureBox { left, top, right, bottom }
    }

    #[test]
    fn a_page_is_lit_new_as_it_is_written_and_fades_over_its_time() {
        let rate = FrameRate::SIXTY;
        let green = Rgb::of_hue(crate::colour::Hue::new(120.0).unwrap());
        let newest = Newest { colour: green, fades: Seconds::new(1.0).unwrap() };
        // Page 1 is shown from the start, page 2 from frame 30, pages 3 and
        // 4 from frame 60 together, and nothing after.
        let shown = |frame: u32| {
            PageNumber(match frame {
                0..30 => 1,
                30..60 => 2,
                _ => 4,
            })
        };
        let colours =
            |frame| page_colours(shown, frame, (newest, Rgb::WHITE), (rate, Easing::Linear));
        // A page shown when the layer appears is not new.
        assert_eq!(colours(0), [Rgb::WHITE, Rgb::WHITE]);
        assert_eq!(colours(10), [Rgb::WHITE, Rgb::WHITE]);
        // A page is new as it is first shown, and fades as it gets older.
        assert_eq!(colours(30)[2], green.blended(Rgb::WHITE, 0.0));
        assert_eq!(colours(45)[2], green.blended(Rgb::WHITE, 0.25));
        // Pages shown at once fade at once, beside an older one fading.
        let both = colours(75);
        assert_eq!((both[3], both[4]), (green.blended(Rgb::WHITE, 0.25), both[3]));
        assert_eq!(both[2], green.blended(Rgb::WHITE, 0.75));
        // And once their time is over, they are the layer's.
        assert_eq!(colours(130), [Rgb::WHITE; 5]);
    }

    #[test]
    fn a_display_s_blocks_cover_whole_pixels_each_one_block_however_the_view_moves() {
        let side = 76.0;
        for (start, scale) in [(0.0, 1.0), (13.37, 110.0 / 76.0), (-4.2, 0.052_63), (91.5, 0.0731)]
        {
            for shift in [0.0, 0.31, 7.77] {
                let view = (start + shift, scale);
                let edges: Vec<f64> =
                    (0..40).map(|at| block_edge(f64::from(at) * side, view, true)).collect();
                // On whole pixels, one after another, with no gap and no
                // pixel shared: each block's right edge is the next one's
                // left, and a block is a pixel at least.
                assert!(edges.iter().all(|edge| edge.fract() == 0.0), "{view:?}");
                assert!(edges.windows(2).all(|two| two[1] - two[0] >= 1.0), "{view:?}");
                // No further than half a pixel from where the view puts it.
                for (at, edge) in edges.iter().enumerate() {
                    let exact = (at as f64 * side - view.0) * view.1;
                    assert!((edge - exact).abs() <= 0.5, "{view:?}");
                }
            }
        }
    }

    #[test]
    fn a_page_on_its_display_stands_on_it_alone_until_it_moves_and_then_on_its_frame() {
        let size = (200, 100);
        // The display's diagram reaches past the layer's left and below
        // it, and lies on pixels already, or does not.
        let display = Some(area(-40.0, 20.0, 150.0, 130.0));
        let pixels = |ground, display, moved| ground_pixels(ground, display, size, moved);
        let frame = PixelBox { near: (0, 0), far: (200, 100) };
        let within = |near, far| PixelBox { near, far };
        // In its frame, the border at full, whatever it shows and however
        // far it has moved; and so on its display when it shows none.
        for moved in [0.0, 0.5, 1.0] {
            assert_eq!(pixels(Ground::Frame, display, moved), (frame, 1.0));
            assert_eq!(pixels(Ground::Display, None, moved), (frame, 1.0));
        }
        // On its display: the box cut to the frame and no border before
        // the move, growing to the frame over it, the border with it, on
        // whole pixels.
        assert_eq!(pixels(Ground::Display, display, 0.0), (within((0, 20), (150, 100)), 0.0));
        assert_eq!(pixels(Ground::Display, display, 0.5), (within((0, 10), (175, 100)), 0.5));
        assert_eq!(pixels(Ground::Display, display, 1.0), (frame, 1.0));
        let between = Some(area(10.4, 10.6, 120.2, 60.5));
        assert_eq!(pixels(Ground::Display, between, 0.0), (within((10, 11), (120, 61)), 0.0));
    }

    #[test]
    fn a_display_s_diagram_box_is_where_its_outermost_blocks_lie() {
        use crate::source::BlockLevel;
        use lambda_library::components::display::grid::Shape;
        // A grid of three blocks by two, ten pixels a side, under a row of
        // blocks cut to the two pixels of its binder's line and over one
        // cut to seven, and a column right of it cut to five.
        let level = BlockLevel { lit: 50, area: 100, off: 40, on: 60 };
        let blocks = Blocks {
            shape: Shape { columns: 3, rows: 2 },
            side: 10,
            levels: vec![level; 6],
            whole: Shape { columns: 4, rows: 4 },
            above: 1,
            diagram: vec![level; 16],
            bounds: (0.0, -2.0, 35.0, 27.0),
        };
        for (mapping, origin) in [
            (Mapping { left: -3.3, top: -6.0, across: 1.7, down: 1.7 }, (0.0, 0.0)),
            (Mapping { left: 2.0, top: 1.0, across: 0.75, down: 0.75 }, (4.5, 3.25)),
        ] {
            let mut accumulator = Accumulator::new(100, 80);
            let levels = (1.0, 0.0, 1.0);
            lay_blocks(&blocks, (mapping, origin), levels, |_| Rgb::WHITE, &mut accumulator);
            let covered: Vec<(u32, u32)> = (0..80)
                .flat_map(|row| (0..100).map(move |column| (column, row)))
                .filter(|&(column, row)| accumulator.pixel(column, row).1 > 0.0)
                .collect();
            let least = |pick: fn(&(u32, u32)) -> u32| covered.iter().map(pick).min().unwrap();
            let most = |pick: fn(&(u32, u32)) -> u32| covered.iter().map(pick).max().unwrap();
            let laid = PictureBox {
                left: f64::from(least(|pixel| pixel.0)),
                top: f64::from(least(|pixel| pixel.1)),
                right: f64::from(most(|pixel| pixel.0) + 1),
                bottom: f64::from(most(|pixel| pixel.1) + 1),
            };
            assert_eq!(diagram_box(&blocks, (mapping, origin)), laid, "{mapping:?}");
            // Every pixel within it covered whole.
            assert!(covered.iter().all(|&(column, row)| accumulator.pixel(column, row).1 >= 1.0));
            let inside = (laid.right - laid.left) * (laid.bottom - laid.top);
            assert_eq!(covered.len() as f64, inside);
        }
    }
}
