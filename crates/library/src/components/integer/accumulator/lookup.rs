//! Rows by lookups: the text of `accumulator_lookup_rows` and
//! `accumulator_lookup_wide_rows`.
//!
//! Every activation keeps a table of its multiples by the magnitudes below
//! 64, and a weight is written, natively, as the paths of its signed digits
//! of six bits, two or three, into the table of its activation
//! ([`LookupRow`](crate::LookupRow)): nothing of a row is compiled as
//! beta-steps.

/// The definitions of the tables of magnitudes below 64, of
/// `accumulator_lookup_rows` and of `accumulator_lookup_wide_rows`.
pub(super) const LOOKUP_ROWS: &str = "
-- Rows by lookups: each activation x keeps a table of m·|x| for the
-- magnitudes m below 64, prepared for adding and built as rows first ask
-- for them, as the tables of the tabled rows are, three choices deep. A
-- row is written natively as λs. s w1 … wn end: a weight is
-- λT a0 a1 k. k e0 e1, where e0 adds or takes away the entry of its low
-- digit from the accumulator of units a0, e1 that of its high digit from
-- the accumulator of sixty-fours a1, and either is the accumulator as it
-- is for a digit zero; the end is λT a0 a1 k f. f a0 a1. Nothing of a row
-- is compiled.
_lookup_table = λL a1 a2 a3. (λc0 c1 c2 c3. λk. k c0 c1 c2 c3)
    (_table_two L a1 a2 a3 _positive_end) (_table_two L a1 a2 a3 (a1 _positive_end))
    (_table_two L a1 a2 a3 (a2 _positive_end)) (_table_two L a1 a2 a3 (a3 _positive_end))
-- A cell of a vector of tables: λc. c table rest.
_lookup_zeros = fix (λz. λc. c _table_nothing_one z)
accumulator_lookup_vector = fix (λself v. v _lookup_zeros (λx rest. (λp. (λT R. λc. c T R)
      (x _table_nothing_one
         (λm. p (λa1 s1 E. E (λa2 s2 a3 s3 y. _lookup_table _stage a1 a2 a3)))
         (λm. p (λs1 a1 E. E (λs2 a2 s3 a3 y. _lookup_table _staged_negated a1 a2 a3))))
      (self rest))
  (accumulator_prepare x)))
_lookup_step = fix (λself cells a0 a1 w. cells (λT rest. w T a0 a1 (self rest)))
_lookup_finish = λa0 a1. integer_add (accumulator_value a0) (accumulator_value (_digit0 (_digit0 (_digit0 a1))))
accumulator_lookup_row = λrow p. row (_lookup_step p _positive_end _positive_end) _lookup_finish
accumulator_lookup_rows = λm. (λrows v. (λp. map (λr. r p) rows) (accumulator_lookup_vector v))
    (map accumulator_lookup_row m)
-- Wide rows by lookups: weights of up to eighteen bits, as three signed
-- digits of six, on the same tables. A weight is λT a0 a1 a2 k. k e0 e1 e2,
-- the third digit's entry added into an accumulator of 4096s, and the end
-- is λT a0 a1 a2 k f. f a0 a1 a2.
_lookup_wide_step = fix (λself cells a0 a1 a2 w. cells (λT rest. w T a0 a1 a2 (self rest)))
_lookup_wide_finish = λa0 a1 a2. integer_add (accumulator_value a0)
    (integer_add (accumulator_value (_digit0 (_digit0 (_digit0 a1))))
      (accumulator_value (_digit0 (_digit0 (_digit0 (_digit0 (_digit0 (_digit0 a2))))))))
accumulator_lookup_wide_row = λrow p. row (_lookup_wide_step p _positive_end _positive_end _positive_end)
    _lookup_wide_finish
accumulator_lookup_wide_rows = λm. (λrows v. (λp. map (λr. r p) rows) (accumulator_lookup_vector v))
    (map accumulator_lookup_wide_row m)
";
