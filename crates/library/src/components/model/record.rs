//! The weights of a model as records: values of a single constructor whose
//! fields are the weights' parts, `λr. r first second …`.

use lambda_term::{TermId, TermStore};

use crate::encoding::scott::Constructors;
use crate::encoding::{DecodeError, DecodeStep, Encoding};
use crate::typed::Signature;

/// A record of `N` fields: one constructor of that many fields.
pub(super) struct Record<const N: usize> {
    /// What the record is called in a [`DecodeStep::Field`]: `"head"`.
    pub(super) name: &'static str,
    /// The count of fields, as a [`Constructors`] reads it.
    pub(super) field_counts: [u32; 1],
}

impl<const N: usize> Record<N> {
    /// The record called `name`.
    pub(super) const fn new(name: &'static str) -> Self {
        assert!(N <= u32::MAX as usize, "a record has at most u32::MAX fields");
        Self { name, field_counts: [N as u32] }
    }

    /// Its one constructor.
    const fn constructors(&self) -> Constructors<'_> {
        Constructors::new(&self.field_counts)
    }

    /// `λr. r field₀ field₁ …`.
    pub(super) fn construct(&self, fields: [TermId; N], store: &mut TermStore) -> TermId {
        self.constructors().construct(0, &fields, store)
    }

    /// The fields of `term`, which should be a record of type `expected`.
    ///
    /// # Errors
    ///
    /// Fails if `term` is not a closed normal form `λr. r a b …` with `N`
    /// fields.
    pub(super) fn fields(
        &self,
        store: &TermStore,
        term: TermId,
        expected: Signature,
    ) -> Result<[TermId; N], DecodeError> {
        let mut fields = Vec::with_capacity(N);
        self.constructors()
            .inspect(store, term, &mut fields)
            .map_err(|found| DecodeError::new(expected, found, term))?;
        Ok(fields.try_into().unwrap_or_else(|_| unreachable!("inspection counted the fields")))
    }

    /// The value of field `position`, which `fields` read out of a record.
    ///
    /// # Errors
    ///
    /// Fails as decoding the field does, with the step into the field in
    /// front of its path.
    pub(super) fn field<T: Encoding>(
        &self,
        store: &TermStore,
        fields: &[TermId; N],
        position: u32,
    ) -> Result<T::Value, DecodeError> {
        T::decode(store, fields[position as usize])
            .map_err(|error| error.within(DecodeStep::Field { constructor: self.name, position }))
    }
}
