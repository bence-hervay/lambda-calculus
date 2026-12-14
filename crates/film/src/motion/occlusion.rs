//! Lines drawn with what lies over them taken out exactly, for a view in
//! which a pixel of the picture is at least a pixel of the frame.
//!
//! Every line is a rectangle of the frame, on whole pixels where it
//! rests. Each part of a pixel shows the lines over it laid one over
//! another in order, the last on top, and the pixel is the area-weighted
//! sum of its parts, put over what the accumulator holds once. So a line
//! laid exactly over another hides it whole, two lines that meet leave no
//! seam between them, and a pixel mixes colours only where an edge of a
//! line crosses it, which at rest none does.
//!
//! The work is done a row of pixels at a time. A row is cut where an edge
//! of a line crosses it into slabs that every line either spans or misses,
//! and a slab is cut at the edges of the lines that span it into pieces,
//! each of which every line either covers or misses.

use super::paint::{Mapping, widened};
use super::tween::Ink;
use crate::raster::Accumulator;

/// A line as a rectangle of the frame, with its light and cover.
#[derive(Clone, Copy, Debug)]
struct Shape {
    left: f64,
    top: f64,
    right: f64,
    bottom: f64,
    /// Its colour times its opacity.
    light: [f32; 3],
    /// Its opacity.
    cover: f32,
}

/// The rectangle of the frame `ink` covers as `mapping` draws it: on
/// whole pixels where it rests, on its way between them where it moves,
/// and at least [`EMPHASISED_THICKNESS`](super::EMPHASISED_THICKNESS)
/// thick across the way it runs if it is emphasised.
fn rectangle(ink: &Ink, mapping: Mapping) -> ((f64, f64), (f64, f64)) {
    let (from, to) = (mapping.snapped(ink.from.rectangle()), mapping.snapped(ink.to.rectangle()));
    let mix = |from: f64, to: f64| from + (to - from) * ink.progress;
    let (mut left, mut top) = (mix(from.0.0, to.0.0), mix(from.0.1, to.0.1));
    let (mut right, mut bottom) = (mix(from.1.0, to.1.0), mix(from.1.1, to.1.1));
    if ink.emphasised {
        if ink.from.is_down() {
            widened(&mut left, &mut right);
        } else {
            widened(&mut top, &mut bottom);
        }
    }
    ((left, top), (right, bottom))
}

/// Draws `inks` into `accumulator` as `mapping` maps them, in the order
/// given and the emphasised ones last, each part of every pixel showing
/// the lines over it laid in that order, and every pixel put once over
/// what the accumulator holds.
pub(super) fn paint_occluded(inks: &[Ink], mapping: Mapping, accumulator: &mut Accumulator) {
    let (width, height) = (f64::from(accumulator.width()), f64::from(accumulator.height()));
    let ordered =
        inks.iter().filter(|ink| !ink.emphasised).chain(inks.iter().filter(|ink| ink.emphasised));
    let shapes: Vec<Shape> = ordered
        .filter(|ink| ink.opacity > 0.0)
        .filter_map(|ink| {
            let ((left, top), (right, bottom)) = rectangle(ink, mapping);
            let (left, top) = (left.max(0.0), top.max(0.0));
            let (right, bottom) = (right.min(width), bottom.min(height));
            let (colour, cover) = (ink.colour, ink.opacity.min(1.0));
            (left < right && top < bottom).then_some(Shape {
                left,
                top,
                right,
                bottom,
                light: [colour.red * cover, colour.green * cover, colour.blue * cover],
                cover,
            })
        })
        .collect();
    if shapes.is_empty() {
        return;
    }
    // The shapes that reach into each row of pixels, in order. They are
    // within the accumulator, so the conversions are in range, and on the
    // frame, so they reach into no more rows than it has pixels.
    let (columns, rows) = (accumulator.width() as usize, accumulator.height() as usize);
    let mut reaching: Vec<Vec<u32>> = vec![Vec::new(); rows];
    for (index, shape) in shapes.iter().enumerate() {
        let (first, last) = (shape.top.floor() as usize, (shape.bottom.ceil() as usize).min(rows));
        for row in &mut reaching[first..last] {
            row.push(index as u32);
        }
    }
    let mut light = vec![[0.0f32; 3]; columns];
    let mut cover = vec![0.0f32; columns];
    let (mut rows_cut, mut columns_cut) = (Vec::<f64>::new(), Vec::<f64>::new());
    let (mut spanning, mut pieces) = (Vec::<u32>::new(), Vec::<([f32; 3], f32)>::new());
    for (row, reach) in reaching.iter().enumerate() {
        if reach.is_empty() {
            continue;
        }
        let (top, bottom) = (row as f64, row as f64 + 1.0);
        rows_cut.clear();
        rows_cut.extend([top, bottom]);
        for &index in reach {
            let shape = &shapes[index as usize];
            rows_cut
                .extend([shape.top, shape.bottom].into_iter().filter(|&y| y > top && y < bottom));
        }
        rows_cut.sort_by(f64::total_cmp);
        rows_cut.dedup();
        let (mut first, mut last) = (columns, 0);
        for slab in rows_cut.windows(2) {
            let (upper, lower) = (slab[0], slab[1]);
            spanning.clear();
            spanning.extend(reach.iter().copied().filter(|&index| {
                let shape = &shapes[index as usize];
                shape.top <= upper && shape.bottom >= lower
            }));
            if spanning.is_empty() {
                continue;
            }
            columns_cut.clear();
            for &index in &spanning {
                let shape = &shapes[index as usize];
                columns_cut.extend([shape.left, shape.right]);
            }
            columns_cut.sort_by(f64::total_cmp);
            columns_cut.dedup();
            pieces.clear();
            pieces.resize(columns_cut.len() - 1, ([0.0; 3], 0.0));
            let at = |x: f64| columns_cut.partition_point(|&cut| cut < x);
            for &index in &spanning {
                let shape = &shapes[index as usize];
                let keep = 1.0 - shape.cover;
                for (piece_light, piece_cover) in &mut pieces[at(shape.left)..at(shape.right)] {
                    for (light, &shape_light) in piece_light.iter_mut().zip(&shape.light) {
                        *light = shape_light + *light * keep;
                    }
                    *piece_cover = shape.cover + *piece_cover * keep;
                }
            }
            let thickness = (lower - upper) as f32;
            for (ends, &(piece_light, piece_cover)) in columns_cut.windows(2).zip(&pieces) {
                if piece_cover == 0.0 {
                    continue;
                }
                let (left, right) = (ends[0], ends[1]);
                let (from, to) = (left.floor() as usize, (right.ceil() as usize).min(columns));
                (first, last) = (first.min(from), last.max(to));
                for column in from..to {
                    let part = (right.min(column as f64 + 1.0) - left.max(column as f64)) as f32
                        * thickness;
                    for (light, &piece_light) in light[column].iter_mut().zip(&piece_light) {
                        *light += piece_light * part;
                    }
                    cover[column] += piece_cover * part;
                }
            }
        }
        for column in first..last {
            if cover[column] > 0.0 {
                accumulator.over_pixel(column as u32, row as u32, light[column], cover[column]);
            }
            light[column] = [0.0; 3];
            cover[column] = 0.0;
        }
    }
}
