//! A matrix held in a form of product as data: the form as a tag and the
//! rows in the form's own encoding.
//!
//! A [`FormedMatrix`] is a model's matrix with the [`ProductForm`] of its
//! product, chosen when its weights are encoded and never by the
//! definition that applies it. Its term as a value, [`TaggedRows`], is
//! data: the pair of the form as a [`FormTag`] and the list of the rows,
//! each in the form's own encoding ([`ProductForm::encode_row`]), so that
//! it is an [`Encoding`](crate::Encoding) and a journal rebuilds it without
//! the library; definitions are code, named and linked, never inside a
//! value. `integer_matrix_apply_formed m v`, one definition for every
//! form, reads the tag once a product and lands in
//! [`accumulator_apply`](crate::Accumulators::apply) on the pair that a
//! session holds ([`FormedRows`](crate::FormedRows)): the form's
//! preparation and the rows made by the form's row.

mod encoding;
mod product;
#[cfg(test)]
mod tests;

pub use self::encoding::{FormTag, TaggedRows};
pub(super) use self::product::definitions;
#[cfg(doc)]
use crate::{FormedMatrix, ProductForm};
