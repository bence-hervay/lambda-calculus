//! Cards: a component introduced by its title, an example in words from
//! which the parts of its term rise and are put together, the reduction,
//! and the result in words, written after the example.
//!
//! An example's beats come one after another, each a fade or a move of
//! the film's [`Tempo`]: its one easing, a short time for every fade and a
//! long one for every move. The example is written large in the middle;
//! its words move down to the bottom of the card and apart; from the words
//! of every part at once the part's term rises, a closed term drawn as it
//! is drawn on its own, starting where its words are and as large, and
//! moving to its place, growing to its size and fading in, as the words
//! stay where they are; the words gather into the caption as the terms
//! move together onto the base that joins them, the applications and the
//! lines down to them, white, which fades in where it stays; the words and
//! the term turn white; the term is reduced, the bits of binary lambda
//! calculus of the term it has reached in the card's top right corner
//! below its count of beta-steps; it turns to the colour of the result;
//! and the result's words appear over it, in that colour, fading in as
//! they set off and then whole, over everything on the card, moving and
//! shrinking to the end of the caption, after an `=`.

mod assembly;
mod layout;
mod replay;
mod words;
mod writing;

pub(super) use self::assembly::draw_parts;
pub(super) use self::layout::{Counts, Layout, Widest};
pub(super) use self::replay::replayed;
pub(super) use self::words::{part_colour, risen_boxes, said_boxes, said_parts, word_boxes};
pub(super) use self::writing::{Lettering, Writing, write_texts};

/// The words and beats of an example the tests of a card share.
#[cfg(test)]
mod examples {
    use crate::colour::Rgb;
    use crate::storyboard::{Beats, Said, StandsFor};
    use crate::time::Seconds;

    /// Words in grey that stand for `stands_for`.
    pub(super) fn said(text: &str, stands_for: StandsFor) -> Said {
        Said { text: text.into(), stands_for, colour: Rgb::grey(0.5) }
    }

    /// An example's beats a second and a half apart.
    pub(super) fn beats() -> Beats {
        let at = |seconds| Seconds::new(seconds).unwrap();
        Beats {
            appears: at(0.0),
            spreads: at(1.0),
            rises: at(2.5),
            gathers: at(4.0),
            whitens: at(5.5),
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::director::examples::{CARD, binary_card, not_true_card};
    use crate::director::layer::LayerState;
    use crate::director::{Director, card};
    use crate::raster::ScreenRect;
    use crate::source::exhibit::exhibit;
    use crate::storyboard::Storyboard;
    use crate::time::FrameIndex;

    #[test]
    fn a_card_s_display_is_averaged_and_stretched_to_three_and_five_eighths_and_left_as_tiles() {
        // Large enough that the line above the grid, two pixels of the
        // diagram high, is drawn over whole pixels of the frame.
        let board = |contrast: &str| {
            crate::storyboard::read(&format!(
                "film 1152x648 30fps\n    background #000000\n    plain #ffffff\n\
                 shot a 5s\nlayer a/card\n    source exhibit display-draw\n    engine stepper\n    \
                 beat 0.2s at 0\n    beat 1.2s at all smooth\n    \
                 style move hold 25% tint keep smooth\n    \
                 camera at 0s fit whole keep margin 6%\n    \
                 title \"Display\" at 0s\n    average at 1.4s over 0.4s\n    stretch at 2s over 0.5s\n    \
                 result \"#X.X/.X./X.X\" hue 120 at 2.7s land 4s\n{contrast}",
            ))
            .unwrap()
        };
        let storyboard = board("");
        let size = storyboard.film.size;
        let (width, height) = (size.width as usize, size.height as usize);
        let screen = ScreenRect { left: 0.0, top: 0.0, width: width as f64, height: height as f64 };
        let layout = exhibit("display-draw").unwrap().interleaved().unwrap();
        let (cycle, cycles) = (f64::from(layout.cycle_side().0), f64::from(layout.cycles().get()));
        let shape = layout.shape();
        let origin = layout.display_origin();
        let origin = (f64::from(origin.column.get()), f64::from(origin.row.get()));
        let dimensions = layout.dimensions();
        let dimensions = (dimensions.width.get(), dimensions.height.get());
        // The middle of the first block of each pixel of the display, its
        // green read at a frame, and whether the drawing lit it; the green
        // of the first block below the grid; and the greens just above the
        // grid's first block and just right of its last.
        let read = |director: &mut Director, frame: u32| {
            director.seek(FrameIndex::new(frame)).unwrap();
            let bytes = director.draw(FrameIndex::new(frame)).unwrap().to_vec();
            let view = director.layers[0].view.unwrap();
            let (across, down) = view.scales(screen);
            let green = |(x, y): (f64, f64)| {
                let (x, y) = ((x - view.left) * across, (y - view.top) * down);
                bytes[(y as usize * width + x as usize) * 3 + 1]
            };
            let pixels: Vec<(u8, bool)> = (0..shape.rows)
                .flat_map(|row| (0..shape.columns).map(move |column| (column, row)))
                .map(|(column, row)| {
                    let x = origin.0 + (f64::from(column) * cycles + 0.5) * cycle;
                    let y = origin.1 + (f64::from(row) * cycles + 0.5) * cycle;
                    (green((x, y)), column == row || column + row == 2)
                })
                .collect();
            assert_eq!(pixels.len(), 9);
            let (columns, rows) = (f64::from(shape.columns), f64::from(shape.rows));
            let below = green((origin.0 + 0.5 * cycle, origin.1 + rows * cycles * cycle + 4.0));
            // The brightest pixel of the frame above the grid, over its
            // columns, and of the diagram right of it, a pixel of the
            // frame clear of the grid, up to a little past the diagram.
            let (grid_right, edge) = (origin.0 + columns * cycles * cycle, 1.0 / across);
            let (diagram_right, diagram_bottom) =
                (f64::from(dimensions.0), f64::from(dimensions.1));
            let (mut above, mut right) = (0, 0);
            for row in 0..height {
                for column in 0..width {
                    let x = view.left + column as f64 / across;
                    let y = view.top + row as f64 / down;
                    let value = bytes[(row * width + column) * 3 + 1];
                    let past = 4.0 * edge;
                    if x > origin.0 + edge
                        && x < grid_right - edge
                        && y > -past
                        && y < origin.1 - edge
                    {
                        above = above.max(value);
                    }
                    if x > grid_right + edge
                        && x < diagram_right + past
                        && y > -past
                        && y < diagram_bottom + past
                    {
                        right = right.max(value);
                    }
                }
            }
            (pixels, below, (above, right))
        };
        let near = |value: u8, share: f64| (f64::from(value) - share * 255.0).abs() <= 2.0;
        let mut director = Director::new(storyboard).unwrap();
        // Before it is averaged, the line of its binder runs above the
        // grid, and more of the diagram right of it.
        let (_, _, (above, right)) = read(&mut director, 40);
        assert!(above > 0 && right > 0, "{above} {right}");
        // Averaged, each block as bright as the share of it its lines
        // light, a lit pixel's a little more than an unlit one's; and
        // nothing above the grid or right of it, not even the binder's line
        // averaged.
        let (pixels, below, beside) = read(&mut director, 57);
        for (value, lit) in pixels {
            let density = layout.block_density(lit);
            let share = density.lit as f64 / density.area as f64;
            assert!(near(value, share), "averaged: {value}, {share}");
        }
        assert!(below > 0, "below the grid: {below}");
        assert_eq!(beside, (0, 0));
        // Stretched, at the display's calibration, the part below the grid
        // in proportion.
        let (pixels, below, beside) = read(&mut director, 78);
        for (value, lit) in pixels {
            assert!(near(value, if lit { 0.625 } else { 0.375 }), "stretched: {value}, {lit}");
        }
        assert!(below > 0, "below the grid: {below}");
        assert_eq!(beside, (0, 0));
        // Turned to the result's green, the grid alone, as tiles: nothing
        // around it.
        let (pixels, below, beside) = read(&mut director, 119);
        for (value, lit) in pixels {
            assert!(near(value, if lit { 0.625 } else { 0.375 }), "turned: {value}, {lit}");
        }
        assert_eq!((below, beside), (0, (0, 0)));
        // Risen to full contrast once stretched: an unlit pixel black and a
        // lit one at full, white and then green.
        let mut director = Director::new(board("    contrast at 2.5s over 0.1s\n")).unwrap();
        for frame in [78, 119] {
            for (value, lit) in read(&mut director, frame).0 {
                assert!(near(value, if lit { 1.0 } else { 0.0 }), "{frame}: {value}, {lit}");
            }
        }
    }

    #[test]
    fn on_every_frame_a_card_s_term_fills_its_room_one_way_at_one_scale_in_its_middle() {
        // 12 + 8 in binary, far wider than high, stretched down; and not
        // true, which keeps its proportions.
        let stretched = card_fills_its_room(binary_card());
        assert!(stretched > 10, "{stretched} frames stretched");
        assert_eq!(card_fills_its_room(not_true_card()), 0);
    }

    /// Checks that on every frame of `storyboard`'s card, its term is in
    /// the middle of its room, as large as fits at one scale across and
    /// down, but stretched across to an eighth of the room's width and
    /// down to a quarter of its height where it would fill less; and how
    /// many frames it is stretched on.
    fn card_fills_its_room(storyboard: Storyboard) -> usize {
        let layer = &storyboard.layers[0];
        let card = layer.card.as_ref().unwrap();
        let size = storyboard.film.size;
        let (width, height) = (size.width as usize, size.height as usize);
        let mut director = Director::new(storyboard.clone()).unwrap();
        let widest = director.layers[0].widest;
        let layout = card::Layout::new(card, (width as f64, height as f64), widest);
        // The room: the free part of the card less half the camera's
        // margin; and its middle.
        let free = (height as f64 - layout.top - layout.bottom, width as f64);
        let room = (0.94 * free.0, 0.94 * free.1);
        let (rows, columns) = (
            (layout.top + 0.03 * free.0, layout.top + 0.97 * free.0),
            (0.03 * free.1, 0.97 * free.1),
        );
        let middle = ((rows.0 + rows.1) / 2.0, (columns.0 + columns.1) / 2.0);
        let screen = ScreenRect { left: 0.0, top: 0.0, width: width as f64, height: height as f64 };
        let mut stretched = 0;
        for frame in 0..director.frames() {
            let bytes = director.draw(FrameIndex::new(frame)).unwrap();
            let (mut seen_rows, mut seen_columns) = ((usize::MAX, 0), (usize::MAX, 0));
            for row in 0..height {
                for column in 0..width {
                    let pixel = &bytes[(row * width + column) * 3..][..3];
                    if pixel[1] > 0 && pixel[0] == 0 {
                        seen_rows = (seen_rows.0.min(row), seen_rows.1.max(row));
                        seen_columns = (seen_columns.0.min(column), seen_columns.1.max(column));
                    }
                }
            }
            assert!(seen_rows.0 <= seen_rows.1, "frame {frame}: no term");
            // Inside the room, a pixel and a half for the edges of lines,
            // which a line in motion between pixels spreads over two.
            let (top, bottom) = (seen_rows.0 as f64, seen_rows.1 as f64 + 1.0);
            let (left, right) = (seen_columns.0 as f64, seen_columns.1 as f64 + 1.0);
            assert!(
                top >= rows.0 - 1.5 && bottom <= rows.1 + 1.5,
                "frame {frame}: rows {top} to {bottom}, the room {rows:?}"
            );
            assert!(
                left >= columns.0 - 1.5 && right <= columns.1 + 1.5,
                "frame {frame}: columns {left} to {right}, the room {columns:?}"
            );
            // Its middle on the room's, within two pixels for the faint
            // ends of lines fading in or out.
            let seen = ((top + bottom) / 2.0, (left + right) / 2.0);
            assert!(
                (seen.0 - middle.0).abs() <= 2.0 && (seen.1 - middle.1).abs() <= 2.0,
                "frame {frame}: the middle at {seen:?}, the room's at {middle:?}"
            );
            // As large as fits: the room filled across or down, within
            // three pixels for the faint ends of lines, unless a pixel of
            // the picture is as large as it may be.
            let (across, down) = director.layers[0].view.unwrap().scales(screen);
            let largest = height as f64 / 24.0;
            if across.max(down) < largest * (1.0 - 1e-9) {
                let short = (room.0 - (bottom - top)).min(room.1 - (right - left));
                assert!(short <= 3.0, "frame {frame}: {short} pixels short of the room");
                // At one scale, unless it would fill less than an eighth of
                // the room's width or a quarter of its height: then
                // stretched that way to fill that much, and no more.
                let (high, wide) = (room.0 / 4.0, room.1 / 8.0);
                assert!(bottom - top >= high - 3.0, "frame {frame}: {} high", bottom - top);
                assert!(right - left >= wide - 3.0, "frame {frame}: {} wide", right - left);
            }
            let (high, wide) = (room.0 / 4.0, room.1 / 8.0);
            if across > down * (1.0 + 1e-9) {
                assert!((right - left - wide).abs() <= 3.0, "frame {frame}: stretched across");
                stretched += 1;
            } else if down > across * (1.0 + 1e-9) {
                assert!((bottom - top - high).abs() <= 3.0, "frame {frame}: stretched down");
                stretched += 1;
            }
        }
        stretched
    }

    #[test]
    fn no_state_of_a_wide_card_is_so_small_that_its_largest_pixel_holds_it_back() {
        let storyboard = binary_card();
        let card = storyboard.layers[0].card.as_ref().unwrap();
        let size = storyboard.film.size;
        let (width, height) = (f64::from(size.width), f64::from(size.height));
        let mut director = Director::new(storyboard.clone()).unwrap();
        let layout = card::Layout::new(card, (width, height), director.layers[0].widest);
        let room = (0.94 * (height - layout.top - layout.bottom), 0.94 * width);
        let slot = &mut director.slots[0];
        let total = slot.reduction.total().unwrap();
        for state in 0..=total {
            let term = slot.reduction.state(state);
            let extent = director.layouter.extent(slot.reduction.store(), term);
            let largest = height / 24.0;
            let filled = (extent.width as f64 * largest / room.1)
                .max(extent.height as f64 * largest / room.0);
            assert!(filled >= 1.0, "state {state}: {filled}");
        }
    }

    #[test]
    fn a_card_drawn_cold_at_a_late_frame_is_drawn_as_when_every_frame_before_it_was() {
        let storyboard = binary_card();
        let mut stepped = Director::new(storyboard.clone()).unwrap();
        let frames: Vec<Vec<u8>> = (0..stepped.frames())
            .map(|frame| stepped.draw(FrameIndex::new(frame)).unwrap().to_vec())
            .collect();
        let last = stepped.frames() - 1;
        for late in [last / 3, last / 2, last] {
            let mut cold = Director::new(storyboard.clone()).unwrap();
            for frame in 0..late {
                cold.skip(FrameIndex::new(frame)).unwrap();
            }
            // Its layer and its reduction as new, as if the film started
            // at this frame.
            let fresh = Director::new(storyboard.clone()).unwrap();
            cold.layers = fresh.layers;
            cold.slots = fresh.slots;
            let drawn = cold.draw(FrameIndex::new(late)).unwrap();
            assert!(drawn == frames[late as usize].as_slice(), "frame {late}");
        }
    }

    #[test]
    fn a_card_s_colours_carried_by_counting_draw_what_walking_each_step_draws() {
        let storyboard = crate::storyboard::read(CARD).unwrap();
        let mut counting = Director::new(storyboard.clone()).unwrap();
        let mut walking = Director::new(storyboard).unwrap();
        for slot in &mut walking.slots {
            slot.motions.walks_alike = true;
        }
        for frame in 0..counting.frames() {
            let index = FrameIndex::new(frame);
            let counted = counting.draw(index).unwrap().to_vec();
            assert!(walking.draw(index).unwrap() == counted.as_slice(), "frame {frame}");
        }
        // The card's colours start all alike, which is what lets them be
        // carried by counting: were they to start otherwise, every step
        // would be walked again, and drawing a card would slow down.
        assert!(counting.layers.iter().all(|layer| layer.carries_alike() == Some(true)));
    }

    #[test]
    fn a_card_on_its_way_into_the_grid_is_drawn_whole_over_the_card_that_follows_it() {
        let first = "film 384x216 30fps\n    background #000000\n    plain #ffffff\n\
             shot a 4s\nlayer a/first\n    source exhibit not-true\n    engine stepper\n    \
             beat 0.2s at 0\n    beat 1s at all smooth\n    style fade\n    \
             place cell 1,1 of 1x2\n    camera at 0s fit whole keep margin 6%\n    \
             title \"first\" at 0s\n    move at 2s over 1.2s to cell 1,3 of 4x4\n";
        let second = "layer a/second\n    source exhibit not-true\n    engine stepper\n    \
             beat 3s at 0\n    style fade\n    place cell 1,1 of 1x2\n    \
             camera at 0s fit whole keep margin 6%\n    title \"second\" at 2s\n    \
             appear at 2s fade 0.3s\n";
        let both = crate::storyboard::read(&format!("{first}{second}")).unwrap();
        let alone = crate::storyboard::read(first).unwrap();
        let frame = FrameIndex::new(78);
        let draw = |storyboard: &Storyboard| {
            let mut director = Director::new(storyboard.clone()).unwrap();
            director.seek(frame).unwrap();
            director.draw(frame).unwrap().to_vec()
        };
        let (with, without) = (draw(&both), draw(&alone));
        // Half way into the grid, over the second card's box.
        let local = both.film.rate.time(frame);
        let moving = LayerState::rectangle(&both.layers[0], &both, local);
        let still = LayerState::rectangle(&both.layers[1], &both, local);
        assert!(moving.top < still.top + still.height && moving.left < still.left + still.width);
        let width = both.film.size.width as usize;
        let inside = |(column, row): (usize, usize)| {
            let (x, y) = (column as f64, row as f64);
            x >= moving.left + 3.0
                && x < moving.left + moving.width - 3.0
                && y >= moving.top + 3.0
                && y < moving.top + moving.height - 3.0
        };
        let (mut covered, mut beside) = (0, 0);
        for row in 0..both.film.size.height as usize {
            for column in 0..width {
                let at = (row * width + column) * 3;
                if inside((column, row)) {
                    assert_eq!(with[at..at + 3], without[at..at + 3], "{column},{row}");
                    covered += 1;
                } else if with[at..at + 3] != without[at..at + 3] {
                    beside += 1;
                }
            }
        }
        // The second card shows beside it.
        assert!(covered > 0 && beside > 0, "{covered} {beside}");
    }

    #[test]
    fn the_terms_of_the_parts_rise_over_their_words_and_no_band_hides_them() {
        let storyboard = crate::storyboard::read(
            "film 384x216 30fps\n    background #000000\n    plain #ffffff\n    \
             tempo smooth 0.2s 0.6s\n\
             shot a 4s\nlayer a/card\n    source exhibit not-true\n    engine stepper\n    \
             beat 3.5s at 0\n    style move hold 25% tint keep smooth\n    \
             camera at 0s fit whole keep margin 6%\n    title \"truth values\" at 0s\n    \
             example at 0s spread 0.3s rise 1s gather 2s white 3s\n    \
             say \"not\" function #ff0000\n    say \"true\" argument 1 #0000ff\n",
        )
        .unwrap();
        let (width, height) = (384, 216);
        let mut director = Director::new(storyboard).unwrap();
        let frames: Vec<Vec<u8>> =
            (0..=36).map(|frame| director.draw(FrameIndex::new(frame)).unwrap().to_vec()).collect();
        let lit = |frame: &[u8], column: usize, row: usize| {
            frame[(row * width + column) * 3..][..3].iter().any(|&channel| channel > 8)
        };
        // Just before the terms rise, the words stand apart along the
        // bottom, and nothing else is in the lower half.
        let before = &frames[29];
        let rows: Vec<usize> = (height / 2..height)
            .filter(|&row| (0..width).any(|column| lit(before, column, row)))
            .collect();
        assert!(!rows.is_empty());
        // A fifth of the way up, each term still over its words, its lines
        // show among them, where only black was.
        let rising = &frames[36];
        let shown = rows
            .iter()
            .flat_map(|&row| (0..width).map(move |column| (column, row)))
            .filter(|&(column, row)| lit(rising, column, row) && !lit(before, column, row))
            .count();
        assert!(shown > 20, "{shown} pixels of the terms among the words");
    }
}
