//! Recording the arguments of an application as a journal stands for
//! them.

use lambda_library::evaluation::{
    ArgumentVisitor, Held, HeldTerm, Kept, Origin, Preparation, PreparedValue, SharedValue,
};
use lambda_library::{Encoding, TermType};
use lambda_syntax::blc::EncodingTooLong;

use super::entry::{Argument, KeptId, Source};
use super::value::ValueId;
use super::{Journal, KeptHistory};

/// Writes the arguments it is shown at the end of a journal's table of
/// arguments, and keeps the first value too long to keep.
pub(super) struct Recorder<'j> {
    journal: &'j mut Journal,
    failure: Option<EncodingTooLong>,
}

impl<'j> Recorder<'j> {
    pub(super) const fn new(journal: &'j mut Journal) -> Self {
        Self { journal, failure: None }
    }

    /// The first value that was too long, if any.
    pub(super) const fn into_failure(self) -> Option<EncodingTooLong> {
        self.failure
    }

    /// `value` kept, or the failure noted.
    fn value<M: Encoding>(&mut self, value: &M::Value) -> Option<ValueId> {
        match self.journal.intern_value::<M>(value) {
            Ok(value) => Some(value),
            Err(error) => {
                self.failure.get_or_insert(error);
                None
            }
        }
    }

    fn push(&mut self, argument: Argument) {
        self.journal.arguments.push(argument);
    }
}

impl ArgumentVisitor for Recorder<'_> {
    /// A value an earlier application returned is named as its result,
    /// any other kept as a value.
    fn value<M: Encoding>(&mut self, value: &M::Value) {
        if let Some(source) = self.value_source::<M>(value) {
            self.push(source.into());
        }
    }

    /// A row of a held constant is named by the constant and the row, and
    /// an entry of a kept list by the list and the entry, if the journal
    /// has seen the list with it; a value passed to many applications, or
    /// an entry of a list the journal has not seen, is kept as any other
    /// value.
    fn shared<M: Encoding>(&mut self, shared: &SharedValue<'_, M::Value>) {
        if let Some(source) = self.source::<M>(shared) {
            self.push(source.into());
        }
    }

    /// A prepared value is named by its definition and the value, as a
    /// shared value is.
    fn prepared<P: Preparation>(
        &mut self,
        prepared: &PreparedValue<'_, <P::Input as TermType>::Value>,
    ) {
        if let Some(from) = self.source::<P::Input>(&prepared.shared()) {
            let by = self.journal.intern_definition(P::NAME);
            self.push(Argument::Prepared { by, from });
        }
    }

    fn held<M: Encoding>(&mut self, held: &Held<M::Value>) {
        let name = self.journal.intern_name(held.name());
        self.push(Argument::Constant(name));
    }

    /// The list's entries past those its history has are kept as values
    /// and added to it. A list shorter than its history, or whose last
    /// entry is not the history's, was cut back since: a new history
    /// starts with the entries before the first that changed.
    fn kept<M: Encoding>(&mut self, kept: &Kept<M::Value>) {
        let name = self.journal.intern_name(kept.name());
        let length = kept.len();
        let current = self.journal.current_kept.get(&name).copied();
        let mut list = match current {
            Some(list) => list,
            None => self.new_history(name, Vec::new()),
        };
        let recorded = self.journal.kept[list.index()].entries.len();
        if length <= recorded && length > 0 {
            // The last entry stands for the rest: a list only grows, or is
            // cut back and grows again.
            let Some(last) = Self::value::<M>(self, &kept.entries()[length - 1]) else { return };
            if self.journal.kept[list.index()].entries[length - 1] != last {
                let kept_before = self.journal.kept[list.index()].entries[..length - 1].to_vec();
                list = self.new_history(name, kept_before);
                self.journal.kept[list.index()].entries.push(last);
            }
        } else if length == 0 && recorded > 0 {
            list = self.new_history(name, Vec::new());
        }
        let recorded = self.journal.kept[list.index()].entries.len();
        for entry in &kept.entries()[recorded.min(length)..] {
            let Some(value) = Self::value::<M>(self, entry) else { return };
            self.journal.kept[list.index()].entries.push(value);
        }
        let length = u32::try_from(length).expect("fewer than 2^32 entries in a kept list");
        self.push(Argument::Kept { list, length });
    }

    fn built<V, T: TermType>(&mut self, held: &HeldTerm<V, T>) {
        let name = self.journal.intern_name(held.name());
        self.push(Argument::Built(name));
    }
}

impl Recorder<'_> {
    /// What stands for `shared` in the journal, or nothing if it is too
    /// long to keep.
    fn source<M: Encoding>(&mut self, shared: &SharedValue<'_, M::Value>) -> Option<Source> {
        match shared.origin() {
            Origin::Row { of, row } => {
                let matrix = self.journal.intern_name(of);
                let row = u32::try_from(row).expect("fewer than 2^32 rows");
                Some(Source::Row { matrix, row })
            }
            Origin::Entry { of, entry } => {
                let name = self.journal.intern_name(of);
                let list = self.journal.current_kept.get(&name).copied().filter(|list| {
                    self.journal.kept[list.index()].entries.len() > entry
                        && Self::value::<M>(self, shared.value())
                            == Some(self.journal.kept[list.index()].entries[entry])
                });
                match list {
                    Some(list) => {
                        let entry = u32::try_from(entry).expect("fewer than 2^32 entries");
                        Some(Source::Entry { list, entry })
                    }
                    None => self.value_source::<M>(shared.value()),
                }
            }
            Origin::Value => self.value_source::<M>(shared.value()),
        }
    }

    /// `value` as the result of the entry that made it, or kept.
    fn value_source<M: Encoding>(&mut self, value: &M::Value) -> Option<Source> {
        let value = Self::value::<M>(self, value)?;
        Some(match self.journal.value(value).producer() {
            Some(producer) => Source::Result(producer),
            None => Source::Value(value),
        })
    }

    /// A new history of the list `name` with `entries`, made its current
    /// one.
    fn new_history(&mut self, name: super::NameId, entries: Vec<ValueId>) -> KeptId {
        let list = KeptId::new(self.journal.kept.len());
        self.journal.kept.push(KeptHistory { name, entries });
        self.journal.current_kept.insert(name, list);
        list
    }
}
