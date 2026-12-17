//! Values the commands take that are written in a form of their own: a
//! pair of counts, a page, a token or none.

use std::str::FromStr;

use lambda_emulate::TokenId;
use lambda_library::components::display::grid::Shape;
use lambda_library::components::display::interleaved::Cycles;

use crate::files::parse_ids;

/// The token a run in a window stops before, or none.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct End(pub Option<TokenId>);

impl FromStr for End {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        if text == "none" {
            return Ok(Self(None));
        }
        let number = text.parse().map_err(|_| format!("`{text}` is no token and not `none`"))?;
        Ok(Self(Some(TokenId::new(number))))
    }
}

/// Two counts written with `separator` between them.
fn two<T: FromStr>(text: &str, separator: char, form: &str) -> Result<(T, T), String> {
    let wrong = || format!("`{text}` is not {form}");
    let (first, second) = text.split_once(separator).ok_or_else(wrong)?;
    Ok((first.parse().map_err(|_| wrong())?, second.parse().map_err(|_| wrong())?))
}

/// A window, `W,K`.
pub fn window(text: &str) -> Result<(u64, u64), String> {
    two(text, ',', "a window W,K")
}

/// A frame's size, `WxH`.
pub fn size(text: &str) -> Result<(u32, u32), String> {
    two(text, 'x', "a size WxH")
}

/// A page, `COLUMNSxROWS`.
pub fn page(text: &str) -> Result<Shape, String> {
    let (columns, rows) = two(text, 'x', "a page COLUMNSxROWS")?;
    Ok(Shape { columns, rows })
}

/// The cycles a pixel of an interleaved display.
pub fn cycles(text: &str) -> Result<Cycles, String> {
    let count = text.parse().map_err(|_| format!("`{text}` is no count of cycles"))?;
    Cycles::new(count).map_err(|error| error.to_string())
}

/// Ids written as numbers between commas or white space.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Ids(pub Vec<TokenId>);

impl FromStr for Ids {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        parse_ids(text).map(Self)
    }
}

/// An entry of a journal and a file, `N=FILE`.
pub fn entry_file(text: &str) -> Result<(usize, String), String> {
    let (entry, path) = text.split_once('=').ok_or_else(|| format!("`{text}` is not N=FILE"))?;
    let entry = entry.parse().map_err(|_| format!("`{entry}` is no entry"))?;
    Ok((entry, path.to_owned()))
}
