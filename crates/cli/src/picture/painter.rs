//! From a term to the bytes of a picture.

use std::io::Write;

use lambda_diagram::export::{bmp, pbm, png, svg, text};
use lambda_diagram::{
    Bitmap, Diagram, Dimensions, ExportOptions, Extent, Height, LayoutError, Layouter, Position,
    RasterFormat, Style, Width,
};
use lambda_term::{TermId, TermStore};

use super::arguments::{BitmapFile, Rendering};
use crate::error::Error;

/// Draws terms of one store as pictures of one kind.
///
/// A painter keeps a [`Layouter`], which remembers what it has measured:
/// the frames of a reduction share almost all of their subterms, and each
/// costs only what is new in it.
///
/// Drawing and writing are two steps. Everything that can refuse a term
/// (the limits, the bounds of a file format) happens in the first, so a
/// file is opened only for a picture that can be written.
pub struct Painter {
    layouter: Layouter,
    rendering: Rendering,
}

/// A term drawn, ready to be written.
pub enum Picture {
    /// The pixels of the diagram.
    Pixels(Canvas),
    /// The segments of the diagram, for vector graphics.
    Segments {
        /// The diagram.
        diagram: Diagram,
        /// Colours and nominal scale.
        export: ExportOptions,
    },
}

/// A bitmap, and the way it is written.
pub struct Canvas {
    bitmap: Bitmap,
    file: BitmapFile,
}

/// How large the diagram of `term` is in `style`, without drawing it: at
/// a cost that does not depend on the answer.
#[must_use]
pub fn extent(store: &TermStore, term: TermId, style: Style) -> Extent {
    Layouter::new(style).extent(store, term)
}

impl Painter {
    /// A painter of pictures in `style`, written as `rendering` says.
    #[must_use]
    pub const fn new(style: Style, rendering: Rendering) -> Self {
        Self { layouter: Layouter::new(style), rendering }
    }

    /// How large the diagram of `term` is, without drawing it.
    pub fn extent(&mut self, store: &TermStore, term: TermId) -> Extent {
        self.layouter.extent(store, term)
    }

    /// Draws the diagram of `term`.
    ///
    /// # Errors
    ///
    /// Fails if the diagram is larger than the limit of the rendering
    /// allows or than its file format can hold.
    pub fn draw(&mut self, store: &TermStore, term: TermId) -> Result<Picture, Error> {
        match self.rendering {
            Rendering::Svg { export, limit } => {
                let diagram = self.layouter.layout(store, term, limit)?;
                Ok(Picture::Segments { diagram, export })
            }
            Rendering::Bitmap { file, limit } => {
                let bitmap = self.layouter.draw(store, term, limit)?;
                Ok(Picture::Pixels(Canvas::new(bitmap, file)?))
            }
        }
    }

    /// A blank canvas just large enough for the diagram of every one of
    /// `terms`, so that a sequence of pictures drawn on it lines up.
    ///
    /// # Errors
    ///
    /// Fails if the rendering is not made of pixels, if one of the
    /// diagrams is larger than a picture can be, or if the canvas would
    /// hold more pixels than the limit of the rendering allows or than its
    /// file format can hold.
    pub fn canvas(
        &mut self,
        store: &TermStore,
        terms: impl IntoIterator<Item = TermId>,
    ) -> Result<Canvas, Error> {
        let Rendering::Bitmap { file, limit } = self.rendering else {
            return Err(Error::usage(
                "an svg picture is as large as its diagram: there is no canvas for it to share",
            ));
        };
        let style = self.layouter.style();
        let (mut width, mut height) = (0, 0);
        for term in terms {
            let extent = self.layouter.extent(store, term);
            let (Ok(columns), Ok(rows)) =
                (u32::try_from(extent.width), u32::try_from(extent.height))
            else {
                return Err(LayoutError::TooLarge { term, extent, style }.into());
            };
            width = width.max(columns);
            height = height.max(rows);
        }
        let dimensions = Dimensions::new(Width::new(width), Height::new(height));
        Canvas::new(Bitmap::new(dimensions, limit)?, file)
    }

    /// Clears `canvas` and draws the diagram of `term` in its top left
    /// corner.
    ///
    /// # Errors
    ///
    /// Fails, with the canvas blank, if the diagram does not fit it.
    pub fn draw_on(
        &mut self,
        store: &TermStore,
        term: TermId,
        canvas: &mut Canvas,
    ) -> Result<(), Error> {
        canvas.bitmap.clear();
        self.layouter.draw_onto(store, term, &mut canvas.bitmap, Position::ORIGIN)?;
        Ok(())
    }
}

impl Picture {
    /// The width and the height of the picture in pixels, before it is
    /// enlarged.
    #[must_use]
    pub const fn dimensions(&self) -> Dimensions {
        match self {
            Self::Pixels(canvas) => canvas.dimensions(),
            Self::Segments { diagram, .. } => diagram.dimensions(),
        }
    }

    /// Writes the picture to `writer`.
    ///
    /// # Errors
    ///
    /// Fails if the writer does.
    pub fn write(&self, writer: &mut dyn Write) -> Result<(), Error> {
        match self {
            Self::Pixels(canvas) => canvas.write(writer),
            Self::Segments { diagram, export } => {
                svg::write_with(diagram, *export, writer)?;
                Ok(())
            }
        }
    }
}

impl Canvas {
    /// A bitmap that `file` can hold.
    fn new(bitmap: Bitmap, file: BitmapFile) -> Result<Self, Error> {
        match file {
            BitmapFile::Raster { format, export, .. } => {
                format.check(bitmap.dimensions(), export.scale)?;
            }
            // Characters are written row by row, however many there are.
            BitmapFile::Blocks | BitmapFile::Ascii => {}
        }
        Ok(Self { bitmap, file })
    }

    /// The width and the height of the canvas in pixels, before it is
    /// enlarged.
    #[must_use]
    pub const fn dimensions(&self) -> Dimensions {
        self.bitmap.dimensions()
    }

    /// Writes the canvas to `writer`.
    ///
    /// # Errors
    ///
    /// Fails if the writer does.
    pub fn write(&self, writer: &mut dyn Write) -> Result<(), Error> {
        let bitmap = &self.bitmap;
        match self.file {
            BitmapFile::Raster { format, export, compression } => match format {
                RasterFormat::Pbm => pbm::write_raw_with(bitmap, export, writer)?,
                RasterFormat::PlainPbm => pbm::write_plain_with(bitmap, export, writer)?,
                RasterFormat::Bmp => bmp::write_with(bitmap, export, writer)?,
                RasterFormat::Png => png::write_with(bitmap, export, compression, writer)?,
            },
            BitmapFile::Blocks => text::write_blocks(bitmap, writer)?,
            BitmapFile::Ascii => text::write_ascii(bitmap, writer)?,
        }
        Ok(())
    }
}
