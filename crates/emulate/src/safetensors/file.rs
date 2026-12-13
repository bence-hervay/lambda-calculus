//! Reading a safetensors file: its header checked field by field, and its
//! tensors checked against each other and against the file.

use std::cmp::Ordering;

use super::dtype::Dtype;
use super::error::{Place, SafetensorsError, SafetensorsErrorKind, TensorField};
use super::view::TensorView;
use crate::json::{self, Data, Kind, LengthLimit, NestingLimit, ParseOptions, Value};

/// The key of the header that holds the metadata, not a tensor.
pub const METADATA_KEY: &str = "__metadata__";

/// The levels a header nests: the header, a tensor's entry, its shape.
const HEADER_NESTING: NestingLimit = NestingLimit::levels(3);

/// The bytes before the header, which give its length.
const LENGTH_BYTES: usize = 8;

/// A safetensors file read: its metadata, and its tensors as views of its
/// bytes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Safetensors<'a> {
    metadata: Vec<(String, String)>,
    /// In the order of their bytes in the file.
    tensors: Vec<TensorView<'a>>,
    /// Positions in `tensors`, in the order of the tensors' names.
    by_name: Vec<usize>,
    header_length: u64,
}

impl<'a> Safetensors<'a> {
    /// The metadata: string fields, in the order of the header.
    #[must_use]
    pub fn metadata(&self) -> &[(String, String)] {
        &self.metadata
    }

    /// The tensors, in the order of their bytes in the file.
    #[must_use]
    pub fn tensors(&self) -> &[TensorView<'a>] {
        &self.tensors
    }

    /// The tensor named `name`, if there is one.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&TensorView<'a>> {
        self.by_name
            .binary_search_by(|&index| self.tensors[index].name().cmp(name))
            .ok()
            .map(|position| &self.tensors[self.by_name[position]])
    }

    /// The bytes of the header, after the eight that give its length.
    #[must_use]
    pub const fn header_length(&self) -> u64 {
        self.header_length
    }
}

/// Reads `file` as safetensors, the header at most
/// [`LengthLimit::DEFAULT`] long.
///
/// # Errors
///
/// As [`read_with`].
pub fn read(file: &[u8]) -> Result<Safetensors<'_>, SafetensorsError> {
    read_with(file, LengthLimit::DEFAULT)
}

/// Reads `file` as safetensors: eight bytes that give the header's length
/// `n`, little-endian; `n` bytes of header, a JSON object that begins with
/// `{` and may be padded with spaces; then the tensors' bytes.
///
/// # Errors
///
/// Fails, saying at which byte, if the header is longer than `limit` or
/// than the file; if it is not JSON or not of the form the format defines
/// (an unknown field or element type included); if a tensor's bytes are
/// not as many as its shape and type need, or go past the end of the file;
/// if two tensors share bytes; or if a byte after the header belongs to no
/// tensor.
pub fn read_with(file: &[u8], limit: LengthLimit) -> Result<Safetensors<'_>, SafetensorsError> {
    let error = |offset, kind| Err(SafetensorsError { offset, kind });
    let Some((length_bytes, rest)) = file.split_first_chunk::<LENGTH_BYTES>() else {
        return error(0, SafetensorsErrorKind::ShortFile { length: file.len() as u64 });
    };
    let header_length = u64::from_le_bytes(*length_bytes);
    if header_length > limit.get() {
        return error(0, SafetensorsErrorKind::HeaderTooLong { length: header_length, limit });
    }
    let available = rest.len() as u64;
    if header_length > available {
        let kind = SafetensorsErrorKind::HeaderPastEnd { length: header_length, available };
        return error(0, kind);
    }
    let (header, data) = rest.split_at(header_length as usize);
    let start = LENGTH_BYTES as u64;
    match header.first() {
        Some(b'{') => {}
        found => return error(start, SafetensorsErrorKind::HeaderStart { found: found.copied() }),
    }
    let object_length =
        header.len() - header.iter().rev().take_while(|&&byte| byte == b' ').count();
    if let Some(&last) = header[..object_length].last()
        && last != b'}'
        && last.is_ascii_whitespace()
    {
        let kind = SafetensorsErrorKind::Padding { found: last };
        return error(start + object_length as u64 - 1, kind);
    }
    let options = ParseOptions { nesting: HEADER_NESTING, length: LengthLimit::UNLIMITED };
    let value =
        json::parse_with(&header[..object_length], options).map_err(|json| SafetensorsError {
            offset: start + json.offset,
            kind: SafetensorsErrorKind::Json(json.kind),
        })?;
    let data_start = start + header_length;
    let entries = Entries::read(value, start)?;
    let tensors = layout(entries, data, data_start)?;
    let mut by_name: Vec<usize> = (0..tensors.tensors.len()).collect();
    by_name
        .sort_by(|&left, &right| tensors.tensors[left].name().cmp(tensors.tensors[right].name()));
    Ok(Safetensors { metadata: tensors.metadata, tensors: tensors.tensors, by_name, header_length })
}

/// A tensor's entry, its fields checked one by one but not yet against the
/// file or each other.
struct Entry {
    name: String,
    dtype: Dtype,
    shape: Vec<usize>,
    begin: u64,
    end: u64,
    /// Where its `data_offsets` stands in the file.
    offsets_at: u64,
}

/// The header's fields, each checked on its own.
struct Entries {
    metadata: Vec<(String, String)>,
    tensors: Vec<Entry>,
}

/// An error at `offset` of the file.
const fn at(offset: u64, kind: SafetensorsErrorKind) -> SafetensorsError {
    SafetensorsError { offset, kind }
}

/// The error of `value`, at `place`, not being of kind `expected`.
fn wrong_kind(value: &Value, start: u64, what: Place, expected: Kind) -> SafetensorsError {
    let kind = SafetensorsErrorKind::WrongKind { what, expected, found: value.kind() };
    at(start + value.offset, kind)
}

impl Entries {
    /// The header's fields, from its JSON, whose offsets count from
    /// `start` in the file.
    fn read(mut header: Value, start: u64) -> Result<Self, SafetensorsError> {
        let Data::Object(object) = &mut header.data else {
            unreachable!("a header that begins with '{{' and is JSON is an object")
        };
        let mut metadata = Vec::new();
        let mut tensors = Vec::new();
        for member in object.take_members() {
            if member.key == METADATA_KEY {
                metadata = read_metadata(&member.value, start)?;
            } else {
                tensors.push(read_entry(member.key, &member.value, start)?);
            }
        }
        Ok(Self { metadata, tensors })
    }
}

/// The metadata: an object of strings.
fn read_metadata(value: &Value, start: u64) -> Result<Vec<(String, String)>, SafetensorsError> {
    let Some(object) = value.as_object() else {
        return Err(wrong_kind(value, start, Place::Metadata, Kind::Object));
    };
    object
        .members()
        .iter()
        .map(|member| match member.value.as_str() {
            Some(text) => Ok((member.key.clone(), text.to_owned())),
            None => Err(wrong_kind(
                &member.value,
                start,
                Place::MetadataField(member.key.clone()),
                Kind::String,
            )),
        })
        .collect()
}

/// A tensor's entry, each field checked on its own.
fn read_entry(name: String, value: &Value, start: u64) -> Result<Entry, SafetensorsError> {
    let Some(object) = value.as_object() else {
        return Err(wrong_kind(value, start, Place::Tensor(name), Kind::Object));
    };
    if let Some(member) =
        object.members().iter().find(|member| member.key.parse::<TensorField>().is_err())
    {
        let kind = SafetensorsErrorKind::UnknownField { tensor: name, field: member.key.clone() };
        return Err(at(start + member.key_offset, kind));
    }
    let field = |field: TensorField| {
        object.get(field.name()).ok_or_else(|| {
            let kind = SafetensorsErrorKind::MissingField { tensor: name.clone(), field };
            at(start + value.offset, kind)
        })
    };
    let (dtype_value, shape_value, offsets_value) =
        (field(TensorField::Dtype)?, field(TensorField::Shape)?, field(TensorField::DataOffsets)?);
    let place = |field| Place::Field { tensor: name.clone(), field };
    let Some(dtype_name) = dtype_value.as_str() else {
        return Err(wrong_kind(dtype_value, start, place(TensorField::Dtype), Kind::String));
    };
    let Ok(dtype) = dtype_name.parse::<Dtype>() else {
        let kind = SafetensorsErrorKind::UnknownDtype { tensor: name, name: dtype_name.to_owned() };
        return Err(at(start + dtype_value.offset, kind));
    };
    let counts = |value: &Value, field: TensorField| -> Result<Vec<u64>, SafetensorsError> {
        let Some(entries) = value.as_array() else {
            return Err(wrong_kind(value, start, place(field), Kind::Array));
        };
        entries
            .iter()
            .enumerate()
            .map(|(index, entry)| {
                entry.as_number().and_then(count).ok_or_else(|| {
                    let kind =
                        SafetensorsErrorKind::NotACount { tensor: name.clone(), field, index };
                    at(start + entry.offset, kind)
                })
            })
            .collect()
    };
    let shape = counts(shape_value, TensorField::Shape)?
        .into_iter()
        .enumerate()
        .map(|(index, length)| {
            usize::try_from(length).map_err(|_| {
                let field = TensorField::Shape;
                let kind = SafetensorsErrorKind::NotACount { tensor: name.clone(), field, index };
                at(start + shape_value.offset, kind)
            })
        })
        .collect::<Result<Vec<usize>, _>>()?;
    let offsets = counts(offsets_value, TensorField::DataOffsets)?;
    let offsets_at = start + offsets_value.offset;
    let &[begin, end] = offsets.as_slice() else {
        let kind = SafetensorsErrorKind::OffsetCount { tensor: name, count: offsets.len() };
        return Err(at(offsets_at, kind));
    };
    Ok(Entry { name, dtype, shape, begin, end, offsets_at })
}

/// The number, if it is written as digits alone, without sign, point or
/// exponent, and fits in a `u64`: the format writes its counts so, and a
/// count written otherwise is refused even if its value is whole.
fn count(number: &json::Number) -> Option<u64> {
    if number.text().bytes().all(|byte| byte.is_ascii_digit()) { number.as_u64() } else { None }
}

/// The file's tensors, read.
struct Layout<'a> {
    metadata: Vec<(String, String)>,
    tensors: Vec<TensorView<'a>>,
}

/// Checks the tensors against the file and each other: each tensor's bytes
/// as many as its shape and type need and inside the file, no two sharing
/// a byte, and every byte some tensor's. `data` is the file after the
/// header, which begins at `data_start` in the file.
fn layout(entries: Entries, data: &[u8], data_start: u64) -> Result<Layout<'_>, SafetensorsError> {
    let available = data.len() as u64;
    for entry in &entries.tensors {
        let tensor = || entry.name.clone();
        if entry.end < entry.begin {
            let kind = SafetensorsErrorKind::ReversedOffsets {
                tensor: tensor(),
                begin: entry.begin,
                end: entry.end,
            };
            return Err(at(entry.offsets_at, kind));
        }
        let elements = entry
            .shape
            .iter()
            .try_fold(1_u64, |product, &length| product.checked_mul(u64::try_from(length).ok()?));
        let expected = elements.and_then(|elements| {
            elements.checked_mul(entry.dtype.size() as u64).map(|bytes| (elements, bytes))
        });
        let Some((elements, expected)) = expected else {
            let kind = SafetensorsErrorKind::TooManyElements { tensor: tensor() };
            return Err(at(entry.offsets_at, kind));
        };
        let found = entry.end - entry.begin;
        if found != expected {
            let kind = SafetensorsErrorKind::WrongLength {
                tensor: tensor(),
                dtype: entry.dtype,
                elements,
                expected,
                found,
            };
            return Err(at(entry.offsets_at, kind));
        }
        if entry.end > available {
            let kind =
                SafetensorsErrorKind::OutOfRange { tensor: tensor(), end: entry.end, available };
            return Err(at(entry.offsets_at, kind));
        }
    }
    let mut order: Vec<usize> = (0..entries.tensors.len()).collect();
    order.sort_by(|&left, &right| {
        let (left, right) = (&entries.tensors[left], &entries.tensors[right]);
        left.begin.cmp(&right.begin).then(left.end.cmp(&right.end))
    });
    let mut covered: u64 = 0;
    let mut last: Option<usize> = None;
    for &index in &order {
        let entry = &entries.tensors[index];
        match entry.begin.cmp(&covered) {
            Ordering::Less => {
                let first = &entries.tensors[last.expect("a tensor ends past zero")];
                let kind = SafetensorsErrorKind::Overlap {
                    first: first.name.clone(),
                    second: entry.name.clone(),
                    begin: entry.begin,
                    end: covered,
                };
                return Err(at(entry.offsets_at, kind));
            }
            Ordering::Greater => {
                let kind = SafetensorsErrorKind::Unclaimed { begin: covered, end: entry.begin };
                return Err(at(data_start + covered, kind));
            }
            Ordering::Equal => {}
        }
        if entry.end > covered {
            covered = entry.end;
            last = Some(index);
        }
    }
    if covered < available {
        let kind = SafetensorsErrorKind::Unclaimed { begin: covered, end: available };
        return Err(at(data_start + covered, kind));
    }
    let mut slots: Vec<Option<Entry>> = entries.tensors.into_iter().map(Some).collect();
    let tensors = order
        .iter()
        .map(|&index| {
            let entry = slots[index].take().expect("each tensor once");
            // The checks above put begin..end inside the data.
            let bytes = &data[entry.begin as usize..entry.end as usize];
            TensorView::new(entry.name, entry.dtype, entry.shape, bytes, data_start + entry.begin)
        })
        .collect();
    Ok(Layout { metadata: entries.metadata, tensors })
}
