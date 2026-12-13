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
//! An image is as large as its diagram unless it is written
//! [on a canvas](write_on) of a size of its own, as the frames of an
//! animation are: the diagram then sits in the top left corner and the
//! background fills the canvas.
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

use super::error::ExportError;
use super::options::ExportOptions;
use super::polarity::Shade;
use crate::diagram::{Diagram, Segment};
use crate::geometry::{Dimensions, Line, Position};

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
/// nothing else decides. A scale that is not the same on both axes also
/// says `preserveAspectRatio="none"`, so that the viewer stretches the
/// picture to that size instead of keeping its proportions.
///
/// The image is one short line of text per segment. They are collected into
/// larger writes here, so `writer` need not be buffered.
///
/// # Errors
///
/// Fails if `writer` does.
pub fn write_with(diagram: &Diagram, options: ExportOptions, writer: impl Write) -> io::Result<()> {
    write_segments(diagram.segments(), diagram.dimensions(), options, writer)
}

/// Writes `diagram` as an SVG image of the size `canvas`, with the diagram
/// in its top left corner, as `options` say.
///
/// The `viewBox` and the background are those of the canvas, and the lines
/// are where [`write_with`] puts them, so images of several diagrams
/// written on one canvas line up: the frames of a reduction, say, on the
/// canvas that [encloses](Dimensions::enclosing) all of them.
///
/// # Errors
///
/// Fails, before writing anything, if the diagram does not lie wholly
/// inside `canvas`. Fails if `writer` does.
pub fn write_on(
    diagram: &Diagram,
    canvas: Dimensions,
    options: ExportOptions,
    writer: impl Write,
) -> Result<(), ExportError> {
    let picture = diagram.dimensions();
    if !canvas.contains_picture(Position::ORIGIN, picture) {
        return Err(ExportError::DoesNotFit { picture: picture.into(), canvas: canvas.into() });
    }
    write_segments(diagram.segments(), canvas, options, writer)?;
    Ok(())
}

/// Writes an SVG image of the size `canvas` that shows `segments`, all of
/// which lie inside it.
pub(crate) fn write_segments(
    segments: &[Segment],
    canvas: Dimensions,
    options: ExportOptions,
    writer: impl Write,
) -> io::Result<()> {
    let mut writer = BufWriter::new(writer);
    let (width, height) = (canvas.width.get(), canvas.height.get());
    let nominal = |side: u32, factor: u32| u64::from(side) * u64::from(factor);
    // An image stretched more one way than the other says that it may be.
    let proportion = if options.scale.is_square() { "" } else { " preserveAspectRatio=\"none\"" };
    let lines = colour(options.polarity.lines());
    let background = colour(options.polarity.background());

    writeln!(
        writer,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" \
         viewBox=\"0 0 {width} {height}\"{proportion} shape-rendering=\"crispEdges\">",
        nominal(width, options.scale.horizontal()),
        nominal(height, options.scale.vertical()),
    )?;
    writeln!(
        writer,
        "<rect class=\"background\" width=\"{width}\" height=\"{height}\" fill=\"{background}\"/>"
    )?;
    writeln!(writer, "<g fill=\"none\" stroke=\"{lines}\" stroke-width=\"1\">")?;
    for segment in segments {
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
        assert!(!header.contains("preserveAspectRatio"));
        // A scale for each axis, which the viewer is told to stretch to.
        let options =
            ExportOptions { scale: Scale::axes(2, 8).unwrap(), ..ExportOptions::default() };
        let mut image = Vec::new();
        write_with(&identity_diagram(), options, &mut image).unwrap();
        let image = String::from_utf8(image).expect("SVG is text");
        let header = image.lines().next().unwrap();
        assert_eq!(attribute(header, "width"), "6");
        assert_eq!(attribute(header, "height"), "24");
        assert_eq!(attribute(header, "preserveAspectRatio"), "none");
    }

    #[test]
    fn a_failing_writer_is_reported() {
        for budget in [0, 100, 200, 300] {
            let result = write(&identity_diagram(), FailingWriter::after(budget));
            assert_eq!(result.unwrap_err().kind(), io::ErrorKind::StorageFull);
            let canvas = dimensions(5, 5);
            let options = ExportOptions::default();
            let result =
                write_on(&identity_diagram(), canvas, options, FailingWriter::after(budget));
            assert!(matches!(result, Err(ExportError::Io(error))
                if error.kind() == io::ErrorKind::StorageFull));
        }
    }

    fn svg_on(diagram: &Diagram, canvas: Dimensions, polarity: Polarity, scale: u32) -> String {
        let options = ExportOptions { polarity, scale: Scale::new(scale).unwrap() };
        let mut image = Vec::new();
        write_on(diagram, canvas, options, &mut image).unwrap();
        String::from_utf8(image).expect("SVG is text")
    }

    #[test]
    fn on_a_canvas_the_image_is_as_large_as_the_canvas_and_the_lines_stay_where_they_are() {
        let expected = "\
<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"14\" height=\"10\" viewBox=\"0 0 7 5\" shape-rendering=\"crispEdges\">
<rect class=\"background\" width=\"7\" height=\"5\" fill=\"#fff\"/>
<g fill=\"none\" stroke=\"#000\" stroke-width=\"1\">
<line class=\"abstraction-line\" data-node=\"2\" x1=\"0\" y1=\"0.5\" x2=\"3\" y2=\"0.5\"/>
<line class=\"variable-stem\" data-node=\"1\" x1=\"1.5\" y1=\"1\" x2=\"1.5\" y2=\"3\"/>
</g>
</svg>
";
        let diagram = identity_diagram();
        assert_eq!(svg_on(&diagram, dimensions(7, 5), Polarity::DarkOnLight, 2), expected);
        // A canvas exactly as large as the diagram is the image of the
        // diagram alone.
        assert_eq!(
            svg_on(&diagram, diagram.dimensions(), Polarity::LightOnDark, 3),
            svg(&diagram, Polarity::LightOnDark, 3)
        );
    }

    #[test]
    fn a_canvas_the_diagram_does_not_lie_inside_is_refused_before_anything_is_written() {
        let diagram = identity_diagram();
        for canvas in [dimensions(2, 3), dimensions(3, 2), dimensions(0, 0), dimensions(2, 99)] {
            let mut image = Vec::new();
            let error =
                write_on(&diagram, canvas, ExportOptions::default(), &mut image).unwrap_err();
            assert!(matches!(error, ExportError::DoesNotFit { picture, canvas: refused }
                if picture == dimensions(3, 3).into() && refused == canvas.into()));
            assert!(image.is_empty(), "nothing is written for {canvas}");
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

        #[test]
        fn the_image_on_a_canvas_shows_the_bitmap_drawn_onto_a_bitmap_of_that_size(
            tree in trees(40, 2),
            alternative in any::<bool>(),
            wider in 0_u32..9,
            higher in 0_u32..9,
        ) {
            let mut store = TermStore::new();
            let term = store.insert_tree(&tree);
            let style = if alternative { Style::Alternative } else { Style::Standard };
            let options = LayoutOptions { style, ..LayoutOptions::default() };
            let diagram = layout_with(&store, term, options).unwrap();
            let own = diagram.dimensions();
            let canvas = dimensions(own.width.get() + wider, own.height.get() + higher);

            let image = svg_on(&diagram, canvas, Polarity::LightOnDark, 1);
            let mut expected = Bitmap::new(canvas, PixelLimit::DEFAULT).unwrap();
            crate::Layouter::new(style)
                .draw_onto(&store, term, &mut expected, crate::Position::ORIGIN)
                .unwrap();
            prop_assert_eq!(rasterize(&image), expected);
        }
    }
}
