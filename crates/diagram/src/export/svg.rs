//! Scalable vector graphics, drawn from the segments.
//!
//! One user unit of the image is one pixel of the diagram. Every segment is
//! a `<line>` with a stroke one unit wide that runs through the middle of the
//! pixels it covers, from the outer edge of its first pixel to the outer edge
//! of its last, so the image shows exactly the bitmap at any whole scale.
//!
//! The image is meant to be restyled and inspected:
//!
//! * every line carries its [`Role`](crate::Role) as its `class`
//!   (`abstraction-line`, `variable-stem`, `application-link`,
//!   `function-stem-extension`, `argument-stem-extension`), and the
//!   background rectangle has the class `background`;
//! * every line carries the handle of the node it was drawn for as
//!   `data-node`, the number [`TermId::to_raw`](lambda_term::TermId::to_raw)
//!   returns, so a tool can find, say, all lines of one redex;
//! * colours are plain presentation attributes, which any style sheet
//!   overrides.
//!
//! ```text
//! <svg xmlns="http://www.w3.org/2000/svg" width="3" height="3" viewBox="0 0 3 3" shape-rendering="crispEdges">
//! <rect class="background" width="3" height="3" fill="#000"/>
//! <g fill="none" stroke="#fff" stroke-width="1">
//! <line class="abstraction-line" data-node="2" x1="0" y1="0.5" x2="3" y2="0.5"/>
//! <line class="variable-stem" data-node="1" x1="1.5" y1="1" x2="1.5" y2="3"/>
//! </g>
//! </svg>
//! ```

use std::io::{self, BufWriter, Write};

use super::options::ExportOptions;
use super::polarity::Shade;
use crate::diagram::Diagram;
use crate::geometry::Line;

/// Writes `diagram` as an SVG image: white lines on black, at a nominal
/// size of one unit per pixel.
///
/// # Errors
///
/// Fails if `writer` does.
pub fn write(diagram: &Diagram, writer: impl Write) -> io::Result<()> {
    write_with(diagram, ExportOptions::default(), writer)
}

/// Writes `diagram` as an SVG image, as `options` say.
///
/// The `viewBox` is the picture in pixels. The
/// [scale](ExportOptions::scale) only sets the nominal size of the image,
/// its `width` and `height`: the size at which a viewer shows it when
/// nothing else decides.
///
/// The image is one short line of text per segment. They are collected into
/// larger writes here, so `writer` need not be buffered.
///
/// # Errors
///
/// Fails if `writer` does.
pub fn write_with(diagram: &Diagram, options: ExportOptions, writer: impl Write) -> io::Result<()> {
    let mut writer = BufWriter::new(writer);
    let dimensions = diagram.dimensions();
    let (width, height) = (dimensions.width.get(), dimensions.height.get());
    let nominal = |side: u32| u64::from(side) * u64::from(options.scale.get());
    let lines = colour(options.polarity.lines());
    let background = colour(options.polarity.background());

    writeln!(
        writer,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" \
         viewBox=\"0 0 {width} {height}\" shape-rendering=\"crispEdges\">",
        nominal(width),
        nominal(height),
    )?;
    writeln!(
        writer,
        "<rect class=\"background\" width=\"{width}\" height=\"{height}\" fill=\"{background}\"/>"
    )?;
    writeln!(writer, "<g fill=\"none\" stroke=\"{lines}\" stroke-width=\"1\">")?;
    for segment in diagram.segments() {
        write!(
            writer,
            "<line class=\"{}\" data-node=\"{}\" ",
            segment.role().name(),
            segment.node().to_raw()
        )?;
        // A pixel is the unit square below and to the right of its
        // coordinates, so its middle is half a unit further on.
        match segment.line() {
            Line::Horizontal { row, left, right } => writeln!(
                writer,
                "x1=\"{left}\" y1=\"{row}.5\" x2=\"{}\" y2=\"{row}.5\"/>",
                u64::from(right.get()) + 1
            )?,
            Line::Vertical { column, top, bottom } => writeln!(
                writer,
                "x1=\"{column}.5\" y1=\"{top}\" x2=\"{column}.5\" y2=\"{}\"/>",
                u64::from(bottom.get()) + 1
            )?,
        }
    }
    writeln!(writer, "</g>\n</svg>")?;
    writer.flush()
}

/// A shade as a colour of a presentation attribute.
const fn colour(shade: Shade) -> &'static str {
    match shade {
        Shade::Black => "#000",
        Shade::White => "#fff",
    }
}

#[cfg(test)]
mod tests {
    use lambda_term::testing::trees;
    use lambda_term::{Index, TermStore};
    use proptest::prelude::*;

    use super::*;
    use crate::bitmap::{Bitmap, Pixel, PixelLimit};
    use crate::diagram::{Role, Style};
    use crate::export::Polarity;
    use crate::geometry::{Column, Row, Scale};
    use crate::layout::LayoutOptions;
    use crate::testing::{FailingWriter, dimensions};
    use crate::{layout, layout_with};

    fn svg(diagram: &Diagram, polarity: Polarity, scale: u32) -> String {
        let options = ExportOptions { polarity, scale: Scale::new(scale).unwrap() };
        let mut image = Vec::new();
        write_with(diagram, options, &mut image).unwrap();
        String::from_utf8(image).expect("SVG is text")
    }

    /// The value of `name="…"` in one line of an image.
    fn attribute<'image>(element: &'image str, name: &str) -> &'image str {
        let start = element.find(&format!(" {name}=\"")).expect("the attribute is present")
            + name.len()
            + 3;
        let length = element[start..].find('"').expect("the attribute is closed");
        &element[start..start + length]
    }

    /// Reads an image written by this module back into pixels: every
    /// `<line>` lights the unit squares its one-unit stroke covers.
    fn rasterize(image: &str) -> Bitmap {
        let header = image.lines().next().expect("an svg element");
        let view_box: Vec<u32> =
            attribute(header, "viewBox").split(' ').map(|number| number.parse().unwrap()).collect();
        let mut bitmap =
            Bitmap::new(dimensions(view_box[2], view_box[3]), PixelLimit::DEFAULT).unwrap();
        // Twice a coordinate, so that the halves are whole numbers.
        let doubled = |text: &str| -> u32 {
            match text.strip_suffix(".5") {
                Some(whole) => 2 * whole.parse::<u32>().unwrap() + 1,
                None => 2 * text.parse::<u32>().unwrap(),
            }
        };
        for element in image.lines().filter(|line| line.starts_with("<line ")) {
            let [x1, y1, x2, y2] =
                ["x1", "y1", "x2", "y2"].map(|name| doubled(attribute(element, name)));
            if y1 == y2 {
                assert!(y1 % 2 == 1 && x1 % 2 == 0 && x2 % 2 == 0 && x1 < x2, "{element}");
                for column in x1 / 2..x2 / 2 {
                    bitmap.set(Column::new(column), Row::new(y1 / 2), Pixel::Lit);
                }
            } else {
                assert!(
                    x1 == x2 && x1 % 2 == 1 && y1 % 2 == 0 && y2 % 2 == 0 && y1 < y2,
                    "{element}"
                );
                for row in y1 / 2..y2 / 2 {
                    bitmap.set(Column::new(x1 / 2), Row::new(row), Pixel::Lit);
                }
            }
        }
        bitmap
    }

    fn identity_diagram() -> Diagram {
        let mut store = TermStore::new();
        let variable = store.var(Index::ZERO);
        let identity = store.abs(variable);
        layout(&store, identity).unwrap()
    }

    #[test]
    fn the_identity_is_written_exactly_as_documented() {
        let expected = "\
<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"3\" height=\"3\" viewBox=\"0 0 3 3\" shape-rendering=\"crispEdges\">
<rect class=\"background\" width=\"3\" height=\"3\" fill=\"#000\"/>
<g fill=\"none\" stroke=\"#fff\" stroke-width=\"1\">
<line class=\"abstraction-line\" data-node=\"2\" x1=\"0\" y1=\"0.5\" x2=\"3\" y2=\"0.5\"/>
<line class=\"variable-stem\" data-node=\"1\" x1=\"1.5\" y1=\"1\" x2=\"1.5\" y2=\"3\"/>
</g>
</svg>
";
        assert_eq!(svg(&identity_diagram(), Polarity::LightOnDark, 1), expected);
    }

    #[test]
    fn the_default_is_white_lines_on_black_at_the_original_size() {
        let mut image = Vec::new();
        write(&identity_diagram(), &mut image).unwrap();
        assert_eq!(
            String::from_utf8(image).unwrap(),
            svg(&identity_diagram(), Polarity::LightOnDark, 1)
        );
    }

    #[test]
    fn polarity_swaps_the_two_colours_and_scale_sets_the_nominal_size() {
        let image = svg(&identity_diagram(), Polarity::DarkOnLight, 16);
        let mut lines = image.lines();
        let header = lines.next().unwrap();
        assert_eq!(attribute(header, "width"), "48");
        assert_eq!(attribute(header, "height"), "48");
        assert_eq!(attribute(header, "viewBox"), "0 0 3 3");
        assert_eq!(attribute(lines.next().unwrap(), "fill"), "#fff");
        let group = lines.next().unwrap();
        assert_eq!(attribute(group, "stroke"), "#000");
        assert_eq!(attribute(group, "stroke-width"), "1");
    }

    #[test]
    fn a_failing_writer_is_reported() {
        for budget in [0, 100, 200, 300] {
            let result = write(&identity_diagram(), FailingWriter::after(budget));
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::StorageFull);
        }
    }

    proptest! {
        #[test]
        fn the_image_has_one_line_per_segment_and_shows_the_bitmap(
            tree in trees(60, 2),
            alternative in any::<bool>(),
        ) {
            let mut store = TermStore::new();
            let term = store.insert_tree(&tree);
            let style = if alternative { Style::Alternative } else { Style::Standard };
            let options = LayoutOptions { style, ..LayoutOptions::default() };
            let diagram = layout_with(&store, term, options).unwrap();
            let image = svg(&diagram, Polarity::LightOnDark, 1);

            let elements: Vec<&str> =
                image.lines().filter(|line| line.starts_with("<line ")).collect();
            prop_assert_eq!(elements.len(), diagram.segments().len());
            for (element, segment) in elements.iter().zip(diagram.segments()) {
                prop_assert_eq!(attribute(element, "class"), segment.role().name());
                let node = segment.node().to_raw().to_string();
                prop_assert_eq!(attribute(element, "data-node"), node);
            }
            for role in Role::ALL {
                let with_class =
                    elements.iter().filter(|element| attribute(element, "class") == role.name());
                let with_role = diagram.segments().iter().filter(|segment| segment.role() == role);
                prop_assert_eq!(with_class.count(), with_role.count());
            }
            prop_assert_eq!(rasterize(&image), diagram.bitmap(PixelLimit::DEFAULT).unwrap());
        }
    }
}
