//! The format a file name stands for.

use std::path::Path;

use lambda_diagram::PictureFormat;

/// The format a file with the name `path` is written in when nothing else
/// says: the first of [`PictureFormat::ALL`] with the extension of the
/// name, which for `.pbm` and `.pgm` is the raw form and for `.txt` the
/// blocks.
#[must_use]
pub fn format_of_path(path: &Path) -> Option<PictureFormat> {
    let extension = path.extension()?.to_str()?;
    PictureFormat::ALL.into_iter().find(|format| format.extension().eq_ignore_ascii_case(extension))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_name_says_its_format_by_its_extension() {
        let of = |name: &str| format_of_path(Path::new(name));
        assert_eq!(of("two.png"), Some(PictureFormat::Png));
        assert_eq!(of("out/two.PNG"), Some(PictureFormat::Png));
        assert_eq!(of("two.bmp"), Some(PictureFormat::Bmp));
        assert_eq!(of("two.pbm"), Some(PictureFormat::Pbm), "the raw form");
        assert_eq!(of("two.pgm"), Some(PictureFormat::Pgm), "the raw form");
        assert_eq!(of("two.svg"), Some(PictureFormat::Svg));
        assert_eq!(of("two.txt"), Some(PictureFormat::Blocks));
        assert_eq!(of("two.gif"), None);
        assert_eq!(of("two"), None);
        assert_eq!(of("png"), None);
    }

    #[test]
    fn the_extension_of_every_format_is_recognised() {
        for format in PictureFormat::ALL {
            let name = format!("picture.{}", format.extension());
            let found = format_of_path(Path::new(&name)).expect("every extension is recognised");
            assert_eq!(found.extension(), format.extension());
        }
    }
}
