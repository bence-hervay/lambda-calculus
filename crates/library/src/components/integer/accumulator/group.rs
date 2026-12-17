//! The accumulator as a group of the library: its components bound by
//! name, listed with their signatures, checked and given their laws.

use lambda_reduce::Fuel;

use super::checks::{check_form, prepared_values, sample_matrices, weight_values};
use super::{
    Accumulators, FormedMatrix, Preparation, ProductForm, Row, Rows, Top, definitions, laws,
};
use crate::components::{Checked, ComponentGroup, GroupSource, Listed, Naming, bind_definitions};
use crate::cost::law::Law;
use crate::library::{Library, LoadError};
use crate::number::Integer;
use crate::reference::{CheckOptions, Checkable, Disagreement, Specified, Supply, check_supplied};
use crate::typed::number::Church;
use crate::typed::{
    Accumulator, Boolean, DigitVector, FormedRows, Function, Function2, Function3, List, LookupRow,
    LookupVector, MultiplierVector, Pair, Prepared, PreparedVector, Signed, TabledVector, TermType,
    TernaryRow, TernaryVector,
};

impl ComponentGroup for Accumulators {
    const FAMILY: &'static str = "integer";

    const NAME: &'static str = "accumulator";

    const NAMING: Naming = Naming::Prefixed(&["accumulator"]);

    fn definitions() -> GroupSource {
        // The label every group of the standard library has, though no file
        // is behind it: the text says on its first lines that it is
        // generated, and by what.
        GroupSource {
            label: "integer/accumulator/definitions.lam".into(),
            text: definitions().into(),
        }
    }

    fn bind(library: &Library) -> Result<Self, LoadError> {
        let [
            value,
            zero,
            add,
            subtract,
            prepare,
            add_prepared,
            subtract_prepared,
            prepared_vector,
            weight,
            row,
            rows,
            plain_vector,
            plain_row,
            plain_rows,
            multiplier,
            dot,
            multiplier_vector,
            multiplier_row,
            multiplier_rows,
            drop_digits,
            top,
            tabled_vector,
            tabled_row,
            tabled_rows,
            digit_vector,
            digit_row,
            digit_rows,
            lookup_vector,
            lookup_row,
            lookup_rows,
            lookup_wide_row,
            lookup_wide_rows,
            ternary_row,
            ternary_four_vector,
            ternary_four_rows,
            ternary_five_vector,
            ternary_five_rows,
            apply,
        ] = bind_definitions(library, &Self::definitions(), Self::NAMES)?;
        Ok(Self {
            zero,
            add,
            subtract,
            value,
            prepare,
            add_prepared,
            subtract_prepared,
            prepared_vector,
            weight,
            row,
            rows,
            plain_vector,
            plain_row,
            plain_rows,
            multiplier,
            dot,
            multiplier_vector,
            multiplier_row,
            multiplier_rows,
            drop_digits,
            top,
            tabled_vector,
            tabled_row,
            tabled_rows,
            digit_vector,
            digit_row,
            digit_rows,
            lookup_vector,
            lookup_row,
            lookup_rows,
            lookup_wide_row,
            lookup_wide_rows,
            ternary_row,
            ternary_four_vector,
            ternary_four_rows,
            ternary_five_vector,
            ternary_five_rows,
            apply,
        })
    }

    fn listing(&self) -> Vec<Listed> {
        let listed =
            |name: &'static str, signature, term| Listed { name: name.into(), signature, term };
        let [vector, row, rows] = [
            Preparation::<PreparedVector>::signature(),
            Row::<PreparedVector>::signature(),
            Rows::signature(),
        ];
        let accumulate = <Function2<Prepared, Accumulator, Accumulator>>::signature();
        vec![
            listed(Self::NAMES[0], <Function<Accumulator, Signed>>::signature(), self.value),
            listed(Self::NAMES[1], Accumulator::signature(), self.zero),
            listed(
                Self::NAMES[2],
                <Function2<Accumulator, Signed, Accumulator>>::signature(),
                self.add,
            ),
            listed(
                Self::NAMES[3],
                <Function2<Accumulator, Signed, Accumulator>>::signature(),
                self.subtract,
            ),
            listed(Self::NAMES[4], <Function<Signed, Prepared>>::signature(), self.prepare),
            listed(Self::NAMES[5], accumulate.clone(), self.add_prepared),
            listed(Self::NAMES[6], accumulate, self.subtract_prepared),
            listed(Self::NAMES[7], vector, self.prepared_vector),
            listed(
                Self::NAMES[8],
                <Function3<Signed, Prepared, Accumulator, Accumulator>>::signature(),
                self.weight,
            ),
            listed(Self::NAMES[9], row, self.row),
            listed(Self::NAMES[10], rows.clone(), self.rows),
            listed(Self::NAMES[11], Preparation::<List<Signed>>::signature(), self.plain_vector),
            listed(Self::NAMES[12], Row::<List<Signed>>::signature(), self.plain_row),
            listed(Self::NAMES[13], rows.clone(), self.plain_rows),
            listed(
                Self::NAMES[14],
                <Function3<Signed, Signed, Accumulator, Accumulator>>::signature(),
                self.multiplier,
            ),
            listed(
                Self::NAMES[15],
                <Function2<List<Signed>, List<Signed>, Signed>>::signature(),
                self.dot,
            ),
            listed(
                Self::NAMES[16],
                Preparation::<MultiplierVector>::signature(),
                self.multiplier_vector,
            ),
            listed(Self::NAMES[17], Row::<MultiplierVector>::signature(), self.multiplier_row),
            listed(Self::NAMES[18], rows.clone(), self.multiplier_rows),
            listed(
                Self::NAMES[19],
                <Function2<Church, Accumulator, Pair<Signed, Boolean>>>::signature(),
                self.drop_digits,
            ),
            listed(Self::NAMES[20], <Top>::signature(), self.top),
            listed(Self::NAMES[21], Preparation::<TabledVector>::signature(), self.tabled_vector),
            listed(Self::NAMES[22], Row::<TabledVector>::signature(), self.tabled_row),
            listed(Self::NAMES[23], rows.clone(), self.tabled_rows),
            listed(Self::NAMES[24], Preparation::<DigitVector>::signature(), self.digit_vector),
            listed(Self::NAMES[25], Row::<DigitVector>::signature(), self.digit_row),
            listed(Self::NAMES[26], rows, self.digit_rows),
            listed(
                Self::NAMES[27],
                Preparation::<LookupVector<3>>::signature(),
                self.lookup_vector,
            ),
            listed(
                Self::NAMES[28],
                <Function2<LookupRow<3, 2>, LookupVector<3>, Signed>>::signature(),
                self.lookup_row,
            ),
            listed(
                Self::NAMES[29],
                <Function2<List<LookupRow<3, 2>>, List<Signed>, List<Signed>>>::signature(),
                self.lookup_rows,
            ),
            listed(
                Self::NAMES[30],
                <Function2<LookupRow<3, 3>, LookupVector<3>, Signed>>::signature(),
                self.lookup_wide_row,
            ),
            listed(
                Self::NAMES[31],
                <Function2<List<LookupRow<3, 3>>, List<Signed>, List<Signed>>>::signature(),
                self.lookup_wide_rows,
            ),
            listed(
                Self::NAMES[32],
                <Function2<TernaryRow<4>, TernaryVector<4>, Signed>>::signature(),
                self.ternary_row,
            ),
            listed(
                Self::NAMES[33],
                Preparation::<TernaryVector<4>>::signature(),
                self.ternary_four_vector,
            ),
            listed(
                Self::NAMES[34],
                <Function2<List<TernaryRow<4>>, List<Signed>, List<Signed>>>::signature(),
                self.ternary_four_rows,
            ),
            listed(
                Self::NAMES[35],
                Preparation::<TernaryVector<5>>::signature(),
                self.ternary_five_vector,
            ),
            listed(
                Self::NAMES[36],
                <Function2<List<TernaryRow<5>>, List<Signed>, List<Signed>>>::signature(),
                self.ternary_five_rows,
            ),
            listed(
                Self::NAMES[37],
                <Function2<FormedRows, List<Signed>, List<Signed>>>::signature(),
                self.apply,
            ),
        ]
    }

    fn check_with(
        &self,
        library: &mut Library,
        fuel: Fuel,
        options: CheckOptions,
    ) -> Result<Vec<Checked>, Disagreement> {
        let mut checked = Vec::new();
        let mut record = |name: &'static str, evaluations: Result<usize, Disagreement>| {
            let evaluations =
                evaluations.map_err(|disagreement| disagreement.in_component(name))?;
            checked.push(Checked { name: name.to_owned(), instantiation: Vec::new(), evaluations });
            Ok::<(), Disagreement>(())
        };
        record(Self::NAMES[0], Checkable::check_with(&self.value(), library, fuel, options))?;
        record(Self::NAMES[1], Checkable::check_with(&self.zero(), library, fuel, options))?;
        record(Self::NAMES[2], Checkable::check_with(&self.add(), library, fuel, options))?;
        record(Self::NAMES[3], Checkable::check_with(&self.subtract(), library, fuel, options))?;
        let mut through = 0;
        for operation in [self.add_prepared, self.subtract_prepared] {
            let composed = self.prepared_and(operation, library.store_mut());
            through += Checkable::check_with(&composed, library, fuel, options)
                .map_err(|disagreement| disagreement.in_component(Self::NAMES[4]))?;
        }
        record(Self::NAMES[4], Ok(through))?;
        let prepare = self.prepare();
        let prepared = move |library: &mut Library| -> Supply<(Specified<Prepared>,)> {
            let store = library.store_mut();
            Ok(prepared_values().into_iter().map(|x| (prepare.apply_to(x, store),)).collect())
        };
        record(
            Self::NAMES[5],
            check_supplied(&self.add_prepared(), prepared.clone(), library, fuel, options),
        )?;
        record(
            Self::NAMES[6],
            check_supplied(&self.subtract_prepared(), prepared, library, fuel, options),
        )?;
        let prepare = self.prepare();
        let weighed = move |library: &mut Library| {
            let store = library.store_mut();
            let mut supplied = Vec::new();
            for w in weight_values() {
                for x in [0, 1, -1, 6, -11, 300] {
                    let w = Specified::<Signed>::value(w.clone(), store);
                    supplied.push((w, prepare.apply_to(Integer::from(x), store)));
                }
            }
            Ok(supplied)
        };
        let (through, on_prepared) =
            check_form(self.prepared_vector(), self.row(), library, fuel, options);
        record(Self::NAMES[7], through)?;
        record(Self::NAMES[8], check_supplied(&self.weight(), weighed, library, fuel, options))?;
        record(Self::NAMES[9], on_prepared)?;
        let matrices = |library: &mut Library| -> Supply<(Specified<List<List<Signed>>>,)> {
            let store = library.store_mut();
            Ok(sample_matrices().into_iter().map(|m| (Specified::value(m, store),)).collect())
        };
        record(Self::NAMES[10], check_supplied(&self.rows(), matrices, library, fuel, options))?;
        let (through, on_prepared) =
            check_form(self.plain_vector(), self.plain_row(), library, fuel, options);
        record(Self::NAMES[11], through)?;
        record(Self::NAMES[12], on_prepared)?;
        record(
            Self::NAMES[13],
            check_supplied(&self.plain_rows(), matrices, library, fuel, options),
        )?;
        record(Self::NAMES[14], Checkable::check_with(&self.multiplier(), library, fuel, options))?;
        record(Self::NAMES[15], Checkable::check_with(&self.dot(), library, fuel, options))?;
        let (through, on_prepared) =
            check_form(self.multiplier_vector(), self.multiplier_row(), library, fuel, options);
        record(Self::NAMES[16], through)?;
        record(Self::NAMES[17], on_prepared)?;
        record(
            Self::NAMES[18],
            check_supplied(&self.multiplier_rows(), matrices, library, fuel, options),
        )?;
        record(
            Self::NAMES[19],
            Checkable::check_with(&self.drop_digits(), library, fuel, options),
        )?;
        record(Self::NAMES[20], Checkable::check_with(&self.top(), library, fuel, options))?;
        let (through, on_prepared) =
            check_form(self.tabled_vector(), self.tabled_row(), library, fuel, options);
        record(Self::NAMES[21], through)?;
        record(Self::NAMES[22], on_prepared)?;
        record(
            Self::NAMES[23],
            Checkable::check_with(&self.tabled_rows(), library, fuel, options),
        )?;
        let (through, on_prepared) =
            check_form(self.digit_vector(), self.digit_row(), library, fuel, options);
        record(Self::NAMES[24], through)?;
        record(Self::NAMES[25], on_prepared)?;
        record(Self::NAMES[26], Checkable::check_with(&self.digit_rows(), library, fuel, options))?;
        let formed = |library: &mut Library| -> Supply<(Specified<FormedRows>,)> {
            let mut supplied = Vec::new();
            for form in ProductForm::ALL {
                for rows in sample_matrices() {
                    if let Ok(matrix) = FormedMatrix::new(form, rows) {
                        supplied.push((Specified::new(matrix.term(library), matrix),));
                    }
                }
            }
            Ok(supplied)
        };
        let (through, on_prepared) =
            check_form(self.lookup_vector(), self.lookup_row(), library, fuel, options);
        record(Self::NAMES[27], through)?;
        record(Self::NAMES[28], on_prepared)?;
        record(
            Self::NAMES[29],
            Checkable::check_with(&self.lookup_rows(), library, fuel, options),
        )?;
        let (_, on_prepared) =
            check_form(self.lookup_vector(), self.lookup_wide_row(), library, fuel, options);
        record(Self::NAMES[30], on_prepared)?;
        record(
            Self::NAMES[31],
            Checkable::check_with(&self.lookup_wide_rows(), library, fuel, options),
        )?;
        let (four_through, four_on_prepared) =
            check_form(self.ternary_vector::<4>(), self.ternary_row::<4>(), library, fuel, options);
        let (five_through, five_on_prepared) =
            check_form(self.ternary_vector::<5>(), self.ternary_row::<5>(), library, fuel, options);
        record(
            Self::NAMES[32],
            four_on_prepared.and_then(|four| five_on_prepared.map(|five| four + five)),
        )?;
        record(Self::NAMES[33], four_through)?;
        record(
            Self::NAMES[34],
            Checkable::check_with(&self.ternary_rows::<4>(), library, fuel, options),
        )?;
        record(Self::NAMES[35], five_through)?;
        record(
            Self::NAMES[36],
            Checkable::check_with(&self.ternary_rows::<5>(), library, fuel, options),
        )?;
        record(Self::NAMES[37], check_supplied(&self.apply(), formed, library, fuel, options))?;
        Ok(checked)
    }

    fn laws(&self) -> Vec<Law> {
        laws::laws(self).into_iter().map(Law::from).collect()
    }
}
