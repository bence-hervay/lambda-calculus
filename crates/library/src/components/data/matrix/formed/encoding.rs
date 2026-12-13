//! A matrix held in a form as a term of data: its form as a tag and its
//! rows in the form's encoding.

use lambda_term::{TermId, TermStore};

use crate::components::integer::accumulator::{FormedMatrix, ProductForm, WeightRow};
use crate::encoding::list::{read_list_with, write_list_of_terms};
use crate::encoding::scott::Constructors;
use crate::encoding::{DecodeError, DecodeStep, Encoding};
use crate::number::Integer;
use crate::typed::{FormedRow, List, Signature, TermType, Typed};

/// A [`ProductForm`] as a term: one constructor of no fields a form, in
/// the order of [`ProductForm::ALL`], so that the `i`th form is
/// `λh₀ … hₖ₋₁. hᵢ` and a definition that matches on it is handed one case
/// a form, in that order.
pub struct FormTag(());

/// A [`FormedMatrix`] as data: the pair of its form, a [`FormTag`], and
/// the list of its rows, each in the form's own encoding
/// ([`ProductForm::encode_row`]): for the forms that compile their rows
/// the [`List`] of the row's [`Signed`](crate::Signed) weights, and for the lookup form
/// the [`LookupRow`](crate::LookupRow) of their paths.
pub struct TaggedRows(());

/// A [`WeightRow`] as data: the pair of its form, a [`FormTag`], and the
/// row in the form's own encoding ([`WeightRow::encode`]), what
/// `integer_matrix_row_formed` makes into the row that runs on a vector
/// prepared for the form.
pub struct TaggedRow(());

/// A vector prepared by the preparation of a form of product, a term of
/// the form's own prepared type ([`ProductForm::preparation`]): what the
/// row of a [`TaggedRow`] made by `integer_matrix_row_formed` runs on. The
/// native value is the vector.
pub struct FormedVector(());

impl TermType for FormedVector {
    type Value = Vec<Integer>;

    fn signature() -> Signature {
        Signature::named("FormedVector")
    }
}

impl TermType for FormTag {
    type Value = ProductForm;

    fn signature() -> Signature {
        Signature::named("FormTag")
    }
}

impl TermType for TaggedRows {
    type Value = FormedMatrix;

    fn signature() -> Signature {
        Signature::named("TaggedRows")
    }
}

/// Every form a constructor of no fields.
const TAGS: Constructors<'static> = Constructors::new(&[0; ProductForm::ALL.len()]);

/// A pair, one constructor of two fields.
pub(super) const PAIR: Constructors<'static> = Constructors::new(&[2]);

/// The position of `form` in [`ProductForm::ALL`], its constructor.
fn alternative(form: ProductForm) -> u32 {
    let position = ProductForm::ALL.iter().position(|&listed| listed == form);
    let position = position.expect("every form is listed in ProductForm::ALL");
    u32::try_from(position).expect("a few forms")
}

impl Encoding for FormTag {
    fn encode(value: &ProductForm, store: &mut TermStore) -> Typed<Self> {
        Typed::assume(TAGS.construct(alternative(*value), &[], store))
    }

    fn decode(store: &TermStore, term: TermId) -> Result<ProductForm, DecodeError> {
        let mut fields = Vec::new();
        let alternative = TAGS
            .inspect(store, term, &mut fields)
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        Ok(ProductForm::ALL[alternative as usize])
    }
}

impl TermType for TaggedRow {
    type Value = WeightRow;

    fn signature() -> Signature {
        Signature::named("TaggedRow")
    }
}

impl Encoding for TaggedRow {
    fn encode(value: &WeightRow, store: &mut TermStore) -> Typed<Self> {
        let tag = FormTag::encode(&value.form(), store).term();
        let row = value.encode(store).term();
        Typed::assume(PAIR.construct(0, &[tag, row], store))
    }

    /// The row is read in the form's own encoding
    /// ([`ProductForm::decode_row`]).
    fn decode(store: &TermStore, term: TermId) -> Result<WeightRow, DecodeError> {
        let mut fields = Vec::new();
        PAIR.inspect(store, term, &mut fields)
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        let [form, row] = fields[..] else {
            unreachable!("inspection checked the constructor against its field count");
        };
        let form = FormTag::decode(store, form).map_err(|error| error.within(DecodeStep::First))?;
        let weights =
            form.decode_row(store, row).map_err(|error| error.within(DecodeStep::Second))?;
        Ok(WeightRow::new(form, 0, &weights)
            .expect("a row in a form's encoding holds only weights the form holds"))
    }
}

impl Encoding for TaggedRows {
    fn encode(value: &FormedMatrix, store: &mut TermStore) -> Typed<Self> {
        let form = value.form();
        let tag = FormTag::encode(&form, store).term();
        let rows: Vec<TermId> = value.rows().iter().map(|row| row.encode(store).term()).collect();
        let rows = write_list_of_terms(&rows, store);
        Typed::assume(PAIR.construct(0, &[tag, rows], store))
    }

    /// Each row is read in the form's own encoding
    /// ([`ProductForm::decode_row`]).
    fn decode(store: &TermStore, term: TermId) -> Result<FormedMatrix, DecodeError> {
        let mut fields = Vec::new();
        PAIR.inspect(store, term, &mut fields)
            .map_err(|found| DecodeError::new(Self::signature(), found, term))?;
        let [form, rows] = fields[..] else {
            unreachable!("inspection checked the constructor against its field count");
        };
        let form = FormTag::decode(store, form).map_err(|error| error.within(DecodeStep::First))?;
        let rows = read_list_with(store, rows, <List<FormedRow>>::signature, |row| {
            form.decode_row(store, row)
        })
        .map_err(|error| error.within(DecodeStep::Second))?;
        Ok(FormedMatrix::new(form, rows)
            .expect("a row in a form's encoding holds only weights the form holds"))
    }
}
