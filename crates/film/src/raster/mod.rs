//! Pixels: rectangles added to a layer with the exact area they cover,
//! layers laid on the frame, text, and the frame in sRGB, every pixel the
//! plain average of the colours it covers.
//!
//! Every pixel of a picture is a unit square. A run of lit pixels is a
//! rectangle; the camera maps it onto the layer, where it may be a
//! fraction of a pixel or hundreds, and wider than high or the other way
//! round. [`Accumulator::add_rectangle`] gives every pixel of the layer
//! the part of its area the rectangle covers, in the rectangle's colour:
//! the box filter, computed exactly (in floating point) rather than left
//! to a scaler. The runs of a picture never overlap, so what a pixel
//! gathers is the average colour of the part of the picture it shows.

mod text;

pub use self::text::TextWriter;
use crate::colour::{Rgb, SrgbTable};
use crate::storyboard::FrameSize;

/// A rectangle of a frame, in pixels, which need not be whole.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct ScreenRect {
    /// The left edge.
    pub left: f64,
    /// The top edge.
    pub top: f64,
    /// The width.
    pub width: f64,
    /// The height.
    pub height: f64,
}

/// What a layer gathers before it is laid on the frame: for every pixel,
/// the light of what covers it and how much of it is covered.
#[derive(Clone, Debug)]
pub struct Accumulator {
    width: u32,
    height: u32,
    light: Vec<[f32; 3]>,
    cover: Vec<f32>,
}

impl Accumulator {
    /// An empty accumulator of `width` × `height` pixels.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Self {
        let pixels = width as usize * height as usize;
        Self { width, height, light: vec![[0.0; 3]; pixels], cover: vec![0.0; pixels] }
    }

    /// Its width.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Its height.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Makes it `width` × `height` and empty, keeping its memory.
    pub fn reset(&mut self, width: u32, height: u32) {
        let pixels = width as usize * height as usize;
        self.width = width;
        self.height = height;
        self.light.clear();
        self.light.resize(pixels, [0.0; 3]);
        self.cover.clear();
        self.cover.resize(pixels, 0.0);
    }

    /// Adds the rectangle from `(left, top)` to `(right, bottom)`, in
    /// pixels of the accumulator, in `colour`, `weight` of it: every pixel
    /// gets the area of it the rectangle covers. What lies outside is cut
    /// off. A negative weight takes away what the same weight added.
    pub fn add_rectangle(&mut self, from: (f64, f64), to: (f64, f64), colour: Rgb, weight: f32) {
        self.cover_pixels(from, to, weight, |light, cover, part| {
            light[0] += colour.red * part;
            light[1] += colour.green * part;
            light[2] += colour.blue * part;
            *cover += part;
        });
    }

    /// Lays the rectangle from `(left, top)` to `(right, bottom)`, in
    /// pixels of the accumulator, in `colour`, `weight` of it, over what
    /// is there: every pixel shows it in the share of its area the
    /// rectangle covers, and what was there in the rest.
    pub fn over_rectangle(&mut self, from: (f64, f64), to: (f64, f64), colour: Rgb, weight: f32) {
        self.cover_pixels(from, to, weight, |light, cover, part| {
            let keep = 1.0 - part;
            light[0] = light[0] * keep + colour.red * part;
            light[1] = light[1] * keep + colour.green * part;
            light[2] = light[2] * keep + colour.blue * part;
            *cover = *cover * keep + part;
        });
    }

    /// Calls `apply` on the light and cover of every pixel the rectangle
    /// from `(left, top)` to `(right, bottom)` covers, with `weight` of
    /// the area of it covered.
    fn cover_pixels(
        &mut self,
        (left, top): (f64, f64),
        (right, bottom): (f64, f64),
        weight: f32,
        mut apply: impl FnMut(&mut [f32; 3], &mut f32, f32),
    ) {
        let (width, height) = (f64::from(self.width), f64::from(self.height));
        let (left, right) = (left.max(0.0), right.min(width));
        let (top, bottom) = (top.max(0.0), bottom.min(height));
        if left >= right || top >= bottom || weight == 0.0 {
            return;
        }
        // Within the accumulator, so the conversions are in range.
        let (first_column, last_column) =
            (left.floor() as usize, (right.ceil() as usize).min(self.width as usize));
        let (first_row, last_row) =
            (top.floor() as usize, (bottom.ceil() as usize).min(self.height as usize));
        let stride = self.width as usize;
        for row in first_row..last_row {
            let row_part = (bottom.min(row as f64 + 1.0) - top.max(row as f64)) as f32;
            if row_part <= 0.0 {
                continue;
            }
            let row_cover = row_part * weight;
            let base = row * stride;
            for column in first_column..last_column {
                let part = (right.min(column as f64 + 1.0) - left.max(column as f64)) as f32;
                if part <= 0.0 {
                    continue;
                }
                apply(
                    &mut self.light[base + column],
                    &mut self.cover[base + column],
                    part * row_cover,
                );
            }
        }
    }

    /// Takes `amount`, from 0 to 1, of everything gathered away: every
    /// pixel keeps the rest of its light and of its cover.
    pub fn fade(&mut self, amount: f32) {
        let keep = 1.0 - amount.clamp(0.0, 1.0);
        for (light, cover) in self.light.iter_mut().zip(&mut self.cover) {
            for channel in light.iter_mut() {
                *channel *= keep;
            }
            *cover *= keep;
        }
    }

    /// Turns every pixel `amount` of the way, from 0 to 1, to `colour` at
    /// the brightness it has: its brightest channel kept, the others as
    /// `colour` has them. What it covers is left as it is.
    pub fn tint(&mut self, colour: Rgb, amount: f32) {
        let brightest = colour.red.max(colour.green).max(colour.blue);
        if amount <= 0.0 || brightest <= 0.0 {
            return;
        }
        let hue = [colour.red / brightest, colour.green / brightest, colour.blue / brightest];
        let keep = 1.0 - amount.min(1.0);
        for light in &mut self.light {
            let value = light[0].max(light[1]).max(light[2]);
            for (channel, &part) in light.iter_mut().zip(&hue) {
                *channel = *channel * keep + value * part * (1.0 - keep);
            }
        }
    }

    /// Lays `light`, premultiplied by `cover`, over the pixel in `column`
    /// and `row`: what a painter worked out for the whole pixel at once.
    ///
    /// # Panics
    ///
    /// Panics if the pixel is outside the accumulator.
    pub fn over_pixel(&mut self, column: u32, row: u32, light: [f32; 3], cover: f32) {
        assert!(column < self.width && row < self.height, "a pixel of the accumulator");
        let index = row as usize * self.width as usize + column as usize;
        let keep = 1.0 - cover.min(1.0);
        for (under, light) in self.light[index].iter_mut().zip(light) {
            *under = light + *under * keep;
        }
        self.cover[index] = cover + self.cover[index] * keep;
    }

    /// Adds `cover` of the pixel in `column` and `row` in `colour`: what a
    /// frame counted exactly. A pixel outside is left alone.
    pub fn add_cover(&mut self, column: u32, row: u32, colour: Rgb, cover: f32) {
        if column >= self.width || row >= self.height {
            return;
        }
        let index = row as usize * self.width as usize + column as usize;
        let light = &mut self.light[index];
        light[0] += colour.red * cover;
        light[1] += colour.green * cover;
        light[2] += colour.blue * cover;
        self.cover[index] += cover;
    }

    /// The light and the cover of the pixel in `column` and `row`.
    #[must_use]
    pub fn pixel(&self, column: u32, row: u32) -> ([f32; 3], f32) {
        let index = row as usize * self.width as usize + column as usize;
        (self.light[index], self.cover[index])
    }
}

/// A box of whole pixels: its top left pixel and the one past its bottom
/// right, each as a column and a row.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PixelBox {
    /// The column and row of its top left pixel.
    pub near: (i64, i64),
    /// The column and row just past its bottom right pixel.
    pub far: (i64, i64),
}

/// A frame being composed, in the values of its colours.
#[derive(Clone, Debug)]
pub struct Canvas {
    size: FrameSize,
    pixels: Vec<Rgb>,
}

impl Canvas {
    /// A canvas of `size`, black.
    #[must_use]
    pub fn new(size: FrameSize) -> Self {
        Self { size, pixels: vec![Rgb::BLACK; size.pixels()] }
    }

    /// Its size.
    #[must_use]
    pub const fn size(&self) -> FrameSize {
        self.size
    }

    /// Paints it all `colour`.
    pub fn fill(&mut self, colour: Rgb) {
        self.pixels.fill(colour);
    }

    /// The colour of a pixel.
    ///
    /// # Panics
    ///
    /// Panics if the pixel is outside the canvas.
    #[must_use]
    pub fn pixel(&self, column: u32, row: u32) -> Rgb {
        assert!(column < self.size.width && row < self.size.height, "a pixel of the canvas");
        self.pixels[row as usize * self.size.width as usize + column as usize]
    }

    /// Lays `colour` over the pixel at `column` and `row`, `amount` of it;
    /// a pixel outside is left alone.
    pub fn blend(&mut self, column: i64, row: i64, colour: Rgb, amount: f32) {
        let (Ok(column), Ok(row)) = (u32::try_from(column), u32::try_from(row)) else {
            return;
        };
        if column >= self.size.width || row >= self.size.height {
            return;
        }
        let pixel = &mut self.pixels[row as usize * self.size.width as usize + column as usize];
        *pixel = pixel.mixed(colour, amount.clamp(0.0, 1.0));
    }

    /// Lays `colour` over the rectangle with corners `(left, top)` and
    /// `(right, bottom)`, in whole pixels, `amount` of it.
    pub fn blend_rectangle(
        &mut self,
        (left, top): (i64, i64),
        (right, bottom): (i64, i64),
        colour: Rgb,
        amount: f32,
    ) {
        let width = i64::from(self.size.width);
        let height = i64::from(self.size.height);
        for row in top.max(0)..bottom.min(height) {
            for column in left.max(0)..right.min(width) {
                self.blend(column, row, colour, amount);
            }
        }
    }

    /// Lays `background` under the pixels of `layer` within `ground`, of
    /// the layer's own pixels, its top left pixel at `(left, top)`, before
    /// the layer is laid on the canvas with [`compose`](Self::compose),
    /// `opacity` of it and `strength` of its lines within that: each of
    /// those pixels takes as much of the background as leaves what was
    /// there `1 − opacity` of the pixel once the layer is laid, so that a
    /// layer fading in on its background mixes with what it covers in
    /// proportion, the lines and the background between them alike. The
    /// rest of the layer stands on nothing, and what it does not cover
    /// shows through.
    pub fn underlay(
        &mut self,
        layer: &Accumulator,
        ((left, top), ground): ((i64, i64), PixelBox),
        background: Rgb,
        (opacity, strength): (f32, f32),
    ) {
        let PixelBox { near, far } = ground;
        let opacity = opacity.clamp(0.0, 1.0);
        if opacity <= 0.0 {
            return;
        }
        let width = i64::from(self.size.width);
        let height = i64::from(self.size.height);
        let rows = near.1.max(0)..far.1.min(i64::from(layer.height));
        let columns = near.0.max(0)..far.0.min(i64::from(layer.width));
        for row in rows {
            let canvas_row = top + row;
            if canvas_row < 0 || canvas_row >= height {
                continue;
            }
            for column in columns.clone() {
                let canvas_column = left + column;
                if canvas_column < 0 || canvas_column >= width {
                    continue;
                }
                // Both within their images, so the indices are in range.
                let index = row as usize * layer.width as usize + column as usize;
                let lines = layer.cover[index].min(1.0) * strength;
                // The layer then keeps `1 − lines·opacity` of the pixel;
                // where it keeps none, nothing under it shows.
                let kept = 1.0 - lines * opacity;
                let amount =
                    if kept <= f32::EPSILON { 1.0 } else { opacity * (1.0 - lines) / kept };
                let pixel = &mut self.pixels
                    [canvas_row as usize * self.size.width as usize + canvas_column as usize];
                *pixel = pixel.mixed(background, amount.clamp(0.0, 1.0));
            }
        }
    }

    /// Lays `layer` on the canvas with its top left pixel at `(left, top)`,
    /// `opacity` of it: each pixel of the canvas keeps the part the layer
    /// does not cover and takes the layer's light for the rest.
    pub fn compose(&mut self, layer: &Accumulator, (left, top): (i64, i64), opacity: f32) {
        if opacity <= 0.0 {
            return;
        }
        let width = i64::from(self.size.width);
        let height = i64::from(self.size.height);
        for row in 0..i64::from(layer.height) {
            let canvas_row = top + row;
            if canvas_row < 0 || canvas_row >= height {
                continue;
            }
            for column in 0..i64::from(layer.width) {
                let canvas_column = left + column;
                if canvas_column < 0 || canvas_column >= width {
                    continue;
                }
                // Both within their images, so the indices are in range.
                let index = row as usize * layer.width as usize + column as usize;
                let cover = layer.cover[index].min(1.0) * opacity;
                if cover <= 0.0 {
                    continue;
                }
                let light = layer.light[index];
                let pixel = &mut self.pixels
                    [canvas_row as usize * self.size.width as usize + canvas_column as usize];
                let keep = 1.0 - cover;
                // The light was gathered with the cover; it is scaled as
                // the cover is clipped to one.
                let scale = opacity / layer.cover[index].max(1.0);
                pixel.red = pixel.red * keep + light[0] * scale;
                pixel.green = pixel.green * keep + light[1] * scale;
                pixel.blue = pixel.blue * keep + light[2] * scale;
            }
        }
    }

    /// The canvas in sRGB, three bytes a pixel, row after row, into
    /// `bytes`.
    pub fn encode(&self, table: &SrgbTable, bytes: &mut Vec<u8>) {
        bytes.clear();
        bytes.reserve(self.pixels.len() * 3);
        for pixel in &self.pixels {
            bytes.push(table.encode(pixel.red));
            bytes.push(table.encode(pixel.green));
            bytes.push(table.encode(pixel.blue));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn total_cover(accumulator: &Accumulator) -> f32 {
        accumulator.cover.iter().sum()
    }

    #[test]
    fn a_fade_takes_away_its_part_of_every_pixel_s_light_and_cover() {
        let mut accumulator = Accumulator::new(4, 2);
        accumulator.add_rectangle((0.0, 0.0), (3.0, 2.0), Rgb::WHITE, 0.8);
        accumulator.fade(0.25);
        let (light, cover) = accumulator.pixel(1, 1);
        assert!(
            (cover - 0.6).abs() < 1e-6 && light.iter().all(|&channel| (channel - 0.6).abs() < 1e-6)
        );
        assert_eq!(accumulator.pixel(3, 0), ([0.0; 3], 0.0));
        // Wholly, and no more than wholly.
        accumulator.fade(2.0);
        assert_eq!(total_cover(&accumulator), 0.0);
    }

    #[test]
    fn a_layer_fading_in_on_its_background_mixes_with_what_it_covers_in_proportion() {
        let size = FrameSize { width: 4, height: 1 };
        let grey = Rgb::grey(0.6);
        // A layer whose first two pixels are covered by its lines, the
        // third half covered and the last empty.
        let mut layer = Accumulator::new(4, 1);
        layer.add_rectangle((0.0, 0.0), (2.5, 1.0), Rgb::grey(0.2), 1.0);
        for (opacity, strength) in [(0.0, 1.0), (0.3, 1.0), (0.5, 1.0), (1.0, 1.0), (0.5, 0.4)] {
            let mut canvas = Canvas::new(size);
            canvas.fill(grey);
            let whole = PixelBox { near: (0, 0), far: (4, 1) };
            canvas.underlay(&layer, ((0, 0), whole), Rgb::BLACK, (opacity, strength));
            canvas.compose(&layer, (0, 0), opacity * strength);
            for (column, cover) in [(0, 1.0), (1, 1.0), (2, 0.5), (3, 0.0)] {
                // The layer on its black background, laid `opacity` of the
                // way over the grey.
                let on_background = 0.2 * cover * strength;
                let expected = 0.6 * (1.0 - opacity) + on_background * opacity;
                let shown = canvas.pixel(column, 0).red;
                assert!((shown - expected).abs() < 1e-5, "{column} at {opacity}: {shown}");
            }
        }
    }

    #[test]
    fn a_layer_standing_on_part_of_its_background_lets_the_rest_show_through() {
        let size = FrameSize { width: 6, height: 3 };
        let grey = Rgb::grey(0.6);
        // A layer two pixels in from the canvas's left, a pixel down, its
        // second and third columns covered by its lines; its background
        // is laid under its first three columns only, and asked for more
        // rows than it has.
        let mut layer = Accumulator::new(4, 2);
        layer.add_rectangle((1.0, 0.0), (3.0, 2.0), Rgb::grey(0.2), 1.0);
        let mut canvas = Canvas::new(size);
        canvas.fill(grey);
        let ground = PixelBox { near: (0, -1), far: (3, 5) };
        canvas.underlay(&layer, ((2, 1), ground), Rgb::BLACK, (1.0, 1.0));
        canvas.compose(&layer, (2, 1), 1.0);
        let shown: Vec<Vec<f32>> = (0..3)
            .map(|row| (0..6).map(|column| canvas.pixel(column, row).red).collect())
            .collect();
        // Black under its first column, its lines over the next two, and
        // the grey through its last, as all around it.
        for row in [1, 2] {
            assert_eq!(shown[row], [0.6, 0.6, 0.0, 0.2, 0.2, 0.6], "{row}");
        }
        assert_eq!(shown[0], [0.6; 6]);
    }

    #[test]
    fn a_rectangle_adds_exactly_its_area() {
        let mut accumulator = Accumulator::new(10, 10);
        accumulator.add_rectangle((1.25, 2.5), (3.75, 2.75), Rgb::WHITE, 1.0);
        assert!((total_cover(&accumulator) - 2.5 * 0.25).abs() < 1e-6);
        // The pixel in column 2, row 2 is covered across and a quarter down.
        assert!((accumulator.pixel(2, 2).1 - 0.25).abs() < 1e-6);
        assert!((accumulator.pixel(1, 2).1 - 0.75 * 0.25).abs() < 1e-6);
        assert_eq!(accumulator.pixel(4, 2).1, 0.0);
    }

    #[test]
    fn a_rectangle_laid_over_shows_in_its_share_of_each_pixel() {
        let mut accumulator = Accumulator::new(4, 4);
        accumulator.add_rectangle((0.0, 0.0), (4.0, 4.0), Rgb::WHITE, 1.0);
        accumulator.over_rectangle((0.0, 1.0), (2.0, 1.5), Rgb::BLACK, 1.0);
        // Half of the pixel is black now, and it is still covered whole.
        let (light, cover) = accumulator.pixel(1, 1);
        assert!((cover - 1.0).abs() < 1e-6 && (light[0] - 0.5).abs() < 1e-6);
        assert_eq!(accumulator.pixel(2, 1), ([1.0; 3], 1.0));
    }

    #[test]
    fn what_lies_outside_is_cut_off() {
        let mut accumulator = Accumulator::new(4, 4);
        accumulator.add_rectangle((-10.0, -10.0), (2.0, 1.0), Rgb::WHITE, 0.5);
        assert!((total_cover(&accumulator) - 2.0 * 0.5).abs() < 1e-6);
        accumulator.add_rectangle((5.0, 0.0), (9.0, 1.0), Rgb::WHITE, 1.0);
        accumulator.add_rectangle((1.0, 1.0), (1.0, 3.0), Rgb::WHITE, 1.0);
        assert!((total_cover(&accumulator) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_layer_covers_what_is_behind_it_by_its_cover() {
        let mut canvas = Canvas::new(FrameSize { width: 2, height: 1 });
        canvas.fill(Rgb::WHITE);
        let mut layer = Accumulator::new(2, 1);
        layer.add_rectangle((0.0, 0.0), (1.0, 1.0), Rgb::BLACK, 1.0);
        layer.add_rectangle((1.0, 0.0), (1.5, 1.0), Rgb::BLACK, 1.0);
        canvas.compose(&layer, (0, 0), 1.0);
        assert_eq!(canvas.pixel(0, 0), Rgb::BLACK);
        assert!((canvas.pixel(1, 0).red - 0.5).abs() < 1e-6);
        // Off the canvas, nothing happens.
        canvas.compose(&layer, (5, 5), 1.0);
    }

    #[test]
    fn a_tint_turns_the_lines_to_its_colour_at_their_brightness() {
        let mut layer = Accumulator::new(3, 1);
        layer.add_rectangle((0.0, 0.0), (1.0, 1.0), Rgb::WHITE, 1.0);
        layer.add_rectangle((1.0, 0.0), (2.0, 1.0), Rgb::grey(0.5), 0.5);
        let colour = Rgb { red: 0.5, green: 0.0, blue: 0.25 };
        let before = (layer.pixel(0, 0), layer.pixel(1, 0));
        layer.tint(colour, 0.0);
        assert_eq!((layer.pixel(0, 0), layer.pixel(1, 0)), before);
        layer.tint(colour, 1.0);
        // White at full brightness in the colour's hue, its brightest
        // channel whole; half a grey as bright as it was; nothing still
        // nothing.
        assert_eq!(layer.pixel(0, 0), ([1.0, 0.0, 0.5], 1.0));
        let (light, cover) = layer.pixel(1, 0);
        let value = before.1.0[0];
        assert!((light[0] - value).abs() < 1e-6 && (light[2] - value / 2.0).abs() < 1e-6);
        assert_eq!((light[1], cover), (0.0, 0.5));
        assert_eq!(layer.pixel(2, 0), ([0.0; 3], 0.0));
    }

    #[test]
    fn a_pixel_shows_the_plain_average_of_the_colours_it_covers() {
        // On black: half covered by white; a quarter by red and a quarter
        // by white; and four pixels of a picture drawn into one, one of
        // them white.
        let mut canvas = Canvas::new(FrameSize { width: 3, height: 1 });
        canvas.fill(Rgb::BLACK);
        let mut layer = Accumulator::new(3, 1);
        layer.add_rectangle((0.0, 0.0), (0.5, 1.0), Rgb::WHITE, 1.0);
        let red = Rgb::from_srgb8(255, 0, 0);
        layer.add_rectangle((1.0, 0.0), (1.25, 1.0), red, 1.0);
        layer.add_rectangle((1.25, 0.0), (1.5, 1.0), Rgb::WHITE, 1.0);
        layer.add_rectangle((2.0, 0.0), (2.5, 0.5), Rgb::WHITE, 1.0);
        canvas.compose(&layer, (0, 0), 1.0);
        let mut bytes = Vec::new();
        canvas.encode(&SrgbTable::new(), &mut bytes);
        assert_eq!(bytes[..3], [128, 128, 128]);
        // The mean of 255, 255, 0, 0 and of 0, 255, 0, 0.
        assert_eq!(bytes[3..6], [128, 64, 64]);
        assert_eq!(bytes[6..], [64, 64, 64]);
    }
}
