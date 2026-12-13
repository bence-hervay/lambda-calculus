//! Writing a safetensors file, so that tests can build the files they
//! read.

use std::fmt::Write as _;

use super::dtype::Dtype;
use super::file::METADATA_KEY;
use crate::json::write_string;

/// A tensor to write: its name, type, shape and bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TensorToWrite<'a> {
    /// The name.
    pub name: &'a str,
    /// The type of the elements.
    pub dtype: Dtype,
    /// The length of each dimension, outermost first.
    pub shape: &'a [usize],
    /// The elements, little-endian, in row-major order.
    pub bytes: &'a [u8],
}

/// The safetensors file of `tensors`, their bytes one after another in
/// the order given, with `metadata` if it is not empty; the header padded
/// with spaces to a multiple of eight bytes, as the format recommends.
///
/// Nothing is checked: a tensor whose bytes do not fit its shape is
/// written as it is, so that tests can build malformed files too.
#[must_use]
pub fn write_safetensors(metadata: &[(&str, &str)], tensors: &[TensorToWrite<'_>]) -> Vec<u8> {
    let mut header = String::from("{");
    let mut separator = "";
    if !metadata.is_empty() {
        header.push('"');
        header.push_str(METADATA_KEY);
        header.push_str("\":{");
        for (index, (key, value)) in metadata.iter().enumerate() {
            if index > 0 {
                header.push(',');
            }
            write_string(&mut header, key).expect("a string takes any text");
            header.push(':');
            write_string(&mut header, value).expect("a string takes any text");
        }
        header.push('}');
        separator = ",";
    }
    let mut begin = 0;
    for tensor in tensors {
        let end = begin + tensor.bytes.len();
        header.push_str(separator);
        write_string(&mut header, tensor.name).expect("a string takes any text");
        write!(
            header,
            ":{{\"dtype\":\"{}\",\"shape\":{:?},\"data_offsets\":[{begin},{end}]}}",
            tensor.dtype, tensor.shape
        )
        .expect("a string takes any text");
        separator = ",";
        begin = end;
    }
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let mut file = Vec::with_capacity(8 + header.len() + begin);
    file.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file.extend_from_slice(header.as_bytes());
    for tensor in tensors {
        file.extend_from_slice(tensor.bytes);
    }
    file
}
