//! Writing the definitions of the accumulator. What is the same for every
//! digit, or for every weight below sixteen, is written by a loop here
//! rather than by hand: the cases differ only in a digit or a carry.

use std::fmt::Write as _;

/// The constructors of the digits, in the order of the accumulator's
/// alternatives after its end.
const DIGITS: [&str; 4] = ["_digit0", "_digit1", "_digit2", "_digit3"];

/// The names the alternatives of a digit are bound to where a digit is
/// written in place: `λe a b c d. b rest` is the digit one.
const ALTERNATIVES: [char; 4] = ['a', 'b', 'c', 'd'];

/// The digit `digit` written in place in front of `rest`, as a constructor
/// would build it, without the beta-step of applying one.
fn in_place(digit: usize, rest: &str) -> String {
    format!("(λe a b c d. {} ({rest}))", ALTERNATIVES[digit])
}

/// `accumulator` taken apart: at its end `positive` or `negative` by its
/// sign, and at a digit the function of that digit.
fn by_digit(accumulator: &str, positive: &str, negative: &str, digits: &[String; 4]) -> String {
    format!("{accumulator} (λs. s {negative} {positive}) {}", digits.join(" "))
}

/// Whether a weight is added or subtracted, and the prefix of the names
/// that differ between the two.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Sign {
    Plus,
    Minus,
}

impl Sign {
    const ALL: [Self; 2] = [Self::Plus, Self::Minus];

    const fn name(self) -> &'static str {
        match self {
            Self::Plus => "plus",
            Self::Minus => "minus",
        }
    }

    /// The multiple of the activation that adds `multiple` times it, as a
    /// weight of this sign uses it: a field of the prepared activation.
    const fn multiple(self, multiple: usize) -> &'static str {
        match (self, multiple) {
            (Self::Plus, 1) => "a1",
            (Self::Plus, 2) => "a2",
            (Self::Plus, _) => "a3",
            (Self::Minus, 1) => "s1",
            (Self::Minus, 2) => "s2",
            (Self::Minus, _) => "s3",
        }
    }
}

/// What a weight of value `value`, below sixteen, does to `accumulator`:
/// its low digit's multiple added at the accumulator's first digit and its
/// high digit's at the second, reaching for the multiples two and three in
/// the activation's `more` when it needs them.
fn weight_body(value: usize, sign: Sign, accumulator: &str) -> String {
    let (low, high) = (value & 3, value >> 2);
    let mut body = accumulator.to_owned();
    if low != 0 {
        body = format!("{} {}", sign.multiple(low), parenthesised(&body, accumulator));
    }
    if high != 0 {
        body = format!("_shift {} {}", sign.multiple(high), parenthesised(&body, accumulator));
    }
    if low >= 2 || high >= 2 {
        body = format!("E (λa2 s2 a3 s3 x. {body})");
    }
    body
}

/// `body` in parentheses unless it is the bare name `accumulator`.
fn parenthesised(body: &str, accumulator: &str) -> String {
    if body == accumulator { body.to_owned() } else { format!("({body})") }
}

/// A tree that takes the low four bits of the binary numeral `bits` apart,
/// one level a bit, and has at each node the leaf of the value read so
/// far: where the numeral ends, the leaf is what the weight is. Past four
/// bits, `beyond` says what to do with the rest.
fn tree(
    bits: &str,
    read: &[bool],
    leaf: &dyn Fn(usize) -> String,
    beyond: &dyn Fn(usize, &str) -> String,
) -> String {
    let value = read.iter().rev().fold(0, |value, &bit| 2 * value + usize::from(bit));
    let indent = "  ".repeat(read.len() + 3);
    if read.len() == 4 {
        let rest = beyond(value, bits);
        return format!("{bits} ({})\n{indent}{rest}\n{indent}{rest}", leaf(value));
    }
    let next = format!("t{}", read.len());
    let branch = |bit: bool| {
        let mut deeper = read.to_vec();
        deeper.push(bit);
        format!("(λ{next}. {})", tree(&next, &deeper, leaf, beyond))
    };
    format!("{bits} ({})\n{indent}{}\n{indent}{}", leaf(value), branch(false), branch(true))
}

/// The representation and the operations on a whole accumulator.
const REPRESENTATION: &str = "\
-- An accumulator is an integer in two's complement, in base four, least
-- significant digit first: _digit0 … _digit3 in front of the rest, and an
-- end that carries the sign, standing for zeros for ever (false) or threes
-- for ever (true). Five alternatives, so a digit is taken apart in six
-- beta-steps. Adding a negative number needs no comparison: the sign is
-- the end, and it is only reached by a carry that runs that far.
_end          = λs e a b c d. e s
_positive_end = _end false
_negative_end = _end true
_digit0 = λr e a b c d. a r
_digit1 = λr e a b c d. b r
_digit2 = λr e a b c d. c r
_digit3 = λr e a b c d. d r
";

/// Reading an accumulator back as an integer, and writing a natural number
/// as one.
const CONVERSIONS: &str = "
-- A natural number, two bits a digit.
_from_natural = fix (λself m. m _positive_end
    (λr. r _positive_end (λs. _digit0 (self s)) (λs. _digit2 (self s)))
    (λr. r (_digit1 _positive_end) (λs. _digit1 (self s)) (λs. _digit3 (self s))))

-- The value in one pass from the top: the integer of the digits above, and
-- for a negative value its magnitude less one, so that no digit needs a
-- predecessor; one successor at the very end makes it the magnitude.
_value = fix (λself x. x (λs. s (_negative binary_zero) integer_zero)
    (λr. self r integer_zero (λm. _positive (_zero_bit (_zero_bit m))) (λm. _negative (binary_double_plus_one (binary_double_plus_one m))))
    (λr. self r (_positive binary_one) (λm. _positive (binary_double_plus_one (_zero_bit m))) (λm. _negative (_zero_bit (binary_double_plus_one m))))
    (λr. self r (_positive (_zero_bit binary_one)) (λm. _positive (_zero_bit (binary_double_plus_one m))) (λm. _negative (binary_double_plus_one (binary_double m))))
    (λr. self r (_positive (binary_double_plus_one binary_one)) (λm. _positive (binary_double_plus_one (binary_double_plus_one m))) (λm. _negative (binary_double (binary_double m)))))
accumulator_value = λx. _value x integer_zero _positive (λm. _negative (binary_successor m))
accumulator_zero  = _positive_end
";

/// Preparing an activation, and the vector of them that rows walk.
const PREPARATION: &str = "
_first  = λa b. a
_second = λa b. b
_stage  = λv. _staged v (λadd add_one subtract subtract_one f. f add subtract)

-- An activation x prepared: λk. k add subtract more, where add and
-- subtract add x to an accumulator and take it away, and more is
-- λsel. sel add2 subtract2 add3 subtract3 x, with the same for 2x and 3x
-- and x itself. Every field is computed when it is first used and then
-- kept: 3x is built only for a weight with a digit three. A negative x
-- swaps the roles: its add subtracts the magnitude.
_unchanged       = λsel. sel (λx. x) (λx. x) (λx. x) (λx. x) integer_zero
_prepared_zero   = λk. k (λx. x) (λx. x) _unchanged
accumulator_prepare = λx. x _prepared_zero
    (λm. (λone two. (λp1 p2. (λa1 s1. λk. k a1 s1
            ((λp3 a2 s2. (λa3 s3. λsel. sel a2 s2 a3 s3 x) (p3 _first) (p3 _second))
              (_stage (_copy (a1 two))) (p2 _first) (p2 _second)))
          (p1 _first) (p1 _second))
        (_stage one) (_stage two))
      (_from_natural m) (_from_natural (_zero_bit m)))
    (λm. (λone two. (λp1 p2. (λa1 s1. λk. k s1 a1
            ((λp3 a2 s2. (λa3 s3. λsel. sel s2 a2 s3 a3 x) (p3 _first) (p3 _second))
              (_stage (_copy (a1 two))) (p2 _first) (p2 _second)))
          (p1 _first) (p1 _second))
        (_stage one) (_stage two))
      (_from_natural m) (_from_natural (_zero_bit m)))
accumulator_add_prepared      = λp acc. p (λadd subtract more. add acc)
accumulator_subtract_prepared = λp acc. p (λadd subtract more. subtract acc)

-- The cells of a vector are a list fused with its activations: a cell
-- λc. c add subtract more rest, so that a row reads an activation and moves
-- on in one step. They go on with zeros for ever: a row longer than the
-- vector meets zeros. A prepared vector holds the cells, for the rows that
-- add up prepared activations, and the vector as it is, for those that
-- multiply integers; it is made once for all the rows of a matrix.
_cell           = λa s e r c. c a s e r
_field_add      = λa s e. a
_field_subtract = λa s e. s
_field_more     = λa s e. e
_entry          = λx rest. (λp. _cell (p _field_add) (p _field_subtract) (p _field_more) rest) (accumulator_prepare x)
_zeros          = fix (λz. _cell (λx. x) (λx. x) _unchanged z)
_cells          = fix (λself v. v _zeros (λx rest. _entry x (self rest)))
accumulator_prepared_vector = λv. (λcells k. k cells v) (_cells v)
";

/// Rows on a prepared vector: dense ones add its prepared activations,
/// plain ones multiply its integers; and rows that are all plain, on the
/// vector as it is.
const ROWS: &str = "
-- A dense row reads back its two accumulators.
_finish     = λV P0 P1. P1 (accumulator_value P0) (λQ. integer_add (accumulator_value P0) (accumulator_value (_digit0 (_digit0 Q))))
_dense_row  = fix (λself row. row _finish (λw rest. _compile_weight w (self rest)))

-- A plain row multiplies and adds integers, as the product did before
-- there were accumulators: with no more than one weight that is not zero,
-- there is nothing to add up. A zero weight does not read its activation.
_plain_end     = λv B. B
_plain_zero    = λnext v B. v B (λx rest. next rest B)
_plain_nonzero = λw next. (λM. λv B. v B (λx rest. next rest (integer_add (M x) B))) (integer_multiply w)
_plain_row     = fix (λself row. row _plain_end
    (λw rest. (λnext. (λnonzero. w (_plain_zero next) (λm. nonzero) (λm. nonzero)) (_plain_nonzero w next)) (self rest)))

-- One walk counts the weights that are not zero, up to two, and builds the
-- plain row as it goes; at the second it gives up and compiles the row
-- dense from the start.
_walk2 = λrow dense plain. dense
_walk1 = fix (λself row dense plain. row (plain _plain_end)
    (λw rest. (λnonzero. w (self rest dense (λc. plain (_plain_zero c))) (λm. nonzero) (λm. nonzero))
      (_walk2 rest dense (λc. plain (_plain_nonzero w c)))))
_walk0 = fix (λself row dense plain. row (plain _plain_end)
    (λw rest. (λnonzero. w (self rest dense (λc. plain (_plain_zero c))) (λm. nonzero) (λm. nonzero))
      (_walk1 rest dense (λc. plain (_plain_nonzero w c)))))
-- A row compiled once, to run on a prepared vector: on its cells if it is
-- dense, on its integers if it is plain.
accumulator_row = λrow. _walk0 row
    ((λcompiled p. p (λcells v. compiled cells _positive_end _no_high)) (_dense_row row))
    (λcompiled p. p (λcells v. compiled v integer_zero))

-- The product: the rows, compiled once, mapped over one preparation of the
-- vector.
accumulator_rows = λm. (λrows v. (λp. map (λr. r p) rows) (accumulator_prepared_vector v)) (map accumulator_row m)

-- Every row plain, on the vector as it is: for a matrix of a few rows, too
-- few to pay for preparing the vector.
accumulator_plain_vector = λv. v
accumulator_plain_row = λrow. (λcompiled v. compiled v integer_zero) (_plain_row row)
accumulator_plain_rows = λm. (λrows v. (λp. map (λr. r p) rows) (accumulator_plain_vector v))
    (map accumulator_plain_row m)
";

/// Products of two numbers that are computed, with one of them used many
/// times: it is prepared once, and the other is read by its digits.
const PRODUCTS: &str = "
-- accumulator_multiplier x y acc is acc + x·y. accumulator_multiplier x,
-- kept, has prepared x once and reads y as it is, by its digits.
accumulator_multiplier = λx. x (λy acc. acc)
    (λm. _multiplier (accumulator_prepare x)) (λm. _multiplier (accumulator_prepare x))

-- The dot product, as long as the shorter vector: accumulator_dot u, kept,
-- has made every entry of u a multiplier once.
_dot_step = λT rest v acc. v acc (λy vs. rest vs (T y acc))
_dot_end  = λv acc. acc
accumulator_dot = λu. (λD v. accumulator_value (D v _positive_end))
    (fold (λx rest. _dot_step (accumulator_multiplier x) rest) _dot_end u)

-- The same as a product of a matrix with a vector, in its two pieces: the
-- entries of the vector made multipliers once, and every row read by its
-- digits on them.
accumulator_multiplier_vector = fold (λx rest. _dot_step (accumulator_multiplier x) rest) _dot_end
accumulator_multiplier_row = λrow D. accumulator_value (D row _positive_end)
accumulator_multiplier_rows = λm. (λrows v. (λp. map (λr. r p) rows) (accumulator_multiplier_vector v))
    (map accumulator_multiplier_row m)

-- The quotient by 4^j, rounded down, and whether anything was dropped:
-- accumulator_drop_digits j acc is pair ⌊acc / 4^j⌋ (acc mod 4^j ≠ 0) for
-- a Church numeral j. The digits dropped are only looked at, not read
-- back, which is all that rounding asks of them; the digits of an end are
-- zeros or threes.
_drop_digit = λnext acc sticky. acc (λs. next (_end s) (s true sticky))
    (λr. next r sticky) (λr. next r true) (λr. next r true) (λr. next r true)
accumulator_drop_digits = λj acc.
    j _drop_digit (λrest sticky. pair (accumulator_value rest) sticky) acc false

-- The top k bits of the magnitude, found: accumulator_top k acc is
-- pair t (pair c s) for a Church numeral k, where c is how many bits of
-- |acc| lie below its top k (none for a number of k bits or fewer), t is
-- ⌊|acc| / 2^c⌋ and s says whether |acc| mod 2^c is not zero.
--
-- The walk up from the lowest digit counts the digits below each one, a
-- count read only where the top bits end, and whether any of them is not
-- zero; at the end it comes back down from the top, taking two bits a
-- digit while bits are wanted. What is still wanted is a chain that says
-- whether two bits, one or none are, made once from k (with the chains
-- for k − 1 and k + 1 beside it). Below zero the digits are read
-- complemented, which is the magnitude less one, and one is added back:
-- to the top bits if nothing below them is set, and once more past k bits
-- if that carries out of them.
_want_one  = λtwo one none. one
_want_none = λtwo one none. none
_wanted = λk. k (λt. t (λa b c. λsel. sel b c (λtwo one none. two b)))
    (λsel. sel _want_none _want_none _want_one)
_top_search = λs t. s
_top_take = λchain top s t. t chain top
_top_plain = λtop count sticky. pair top (pair count sticky)
_top_magnitude = λP top count sticky. (λt. binary_equal t P
        (pair (binary_halve t) (pair (binary_successor count) (binary_is_odd t)))
        (pair t (pair count sticky)))
    (sticky top (binary_successor top))
-- A digit d on the way down, given the count n of the digits below it,
-- whether any of them is set, s, the state from above and the digits
-- below, next: the top bits so far and what is still wanted. Each digit
-- has its own, read as it is or, below zero, complemented.
_top_plain_digits = λK F sel. sel
    (λn s st next. st
      (next _top_search)
      (λchain top. chain (λr. next (_top_take r (_zero_bit (_zero_bit top))))
        (F (_zero_bit top) (binary_double_plus_one n) s)
        (F top (_zero_bit (binary_successor n)) s)))
    (λn s st next. st
      (K (λCkm1 Ck. Ck (λr. next (_top_take Ckm1 binary_one)) (next (_top_take Ckm1 binary_one))
        (F binary_zero (binary_double_plus_one n) true)))
      (λchain top. chain (λr. next (_top_take r (binary_double_plus_one (_zero_bit top))))
        (F (_zero_bit top) (binary_double_plus_one n) true)
        (F top (_zero_bit (binary_successor n)) true)))
    (λn s st next. st
      (K (λCkm1 Ck. Ck (λr. next (_top_take r (_zero_bit binary_one)))
        (F binary_one (binary_double_plus_one n) s)
        (F binary_zero (_zero_bit (binary_successor n)) true)))
      (λchain top. chain (λr. next (_top_take r (_zero_bit (binary_double_plus_one top))))
        (F (binary_double_plus_one top) (binary_double_plus_one n) s)
        (F top (_zero_bit (binary_successor n)) true)))
    (λn s st next. st
      (K (λCkm1 Ck. Ck (λr. next (_top_take r (binary_double_plus_one binary_one)))
        (F binary_one (binary_double_plus_one n) true)
        (F binary_zero (_zero_bit (binary_successor n)) true)))
      (λchain top. chain (λr. next (_top_take r (binary_double_plus_one (binary_double_plus_one top))))
        (F (binary_double_plus_one top) (binary_double_plus_one n) true)
        (F top (_zero_bit (binary_successor n)) true)))
_top_negative_digits = λK F sel. sel
    (λn s st next. st
      (K (λCkm1 Ck. Ck (λr. next (_top_take r (binary_double_plus_one binary_one)))
        (F binary_one (binary_double_plus_one n) s)
        (F binary_zero (_zero_bit (binary_successor n)) s)))
      (λchain top. chain (λr. next (_top_take r (binary_double_plus_one (binary_double_plus_one top))))
        (F (binary_double_plus_one top) (binary_double_plus_one n) s)
        (F top (_zero_bit (binary_successor n)) s)))
    (λn s st next. st
      (K (λCkm1 Ck. Ck (λr. next (_top_take r (_zero_bit binary_one)))
        (F binary_one (binary_double_plus_one n) true)
        (F binary_zero (_zero_bit (binary_successor n)) true)))
      (λchain top. chain (λr. next (_top_take r (_zero_bit (binary_double_plus_one top))))
        (F (binary_double_plus_one top) (binary_double_plus_one n) true)
        (F top (_zero_bit (binary_successor n)) true)))
    (λn s st next. st
      (K (λCkm1 Ck. Ck (λr. next (_top_take Ckm1 binary_one)) (next (_top_take Ckm1 binary_one))
        (F binary_zero (binary_double_plus_one n) s)))
      (λchain top. chain (λr. next (_top_take r (binary_double_plus_one (_zero_bit top))))
        (F (_zero_bit top) (binary_double_plus_one n) s)
        (F top (_zero_bit (binary_successor n)) true)))
    (λn s st next. st
      (next _top_search)
      (λchain top. chain (λr. next (_top_take r (_zero_bit (_zero_bit top))))
        (F (_zero_bit top) (binary_double_plus_one n) true)
        (F top (_zero_bit (binary_successor n)) true)))
_top_up = λP N. P (λP0 P1 P2 P3. N (λN0 N1 N2 N3. fix (λself B n s acc. acc
    (λsign. B sign _top_search)
    (λr. self (λneg. neg (λst. N0 n s st (B neg)) (λst. P0 n s st (B neg))) (binary_successor n) s r)
    (λr. self (λneg. neg (λst. N1 n s st (B neg)) (λst. P1 n s st (B neg))) (binary_successor n) true r)
    (λr. self (λneg. neg (λst. N2 n s st (B neg)) (λst. P2 n s st (B neg))) (binary_successor n) true r)
    (λr. self (λneg. neg (λst. N3 n s st (B neg)) (λst. P3 n s st (B neg))) (binary_successor n) true r))))
_top_bottom = λFN neg. (λF st. st (F binary_zero binary_zero false) (λchain top. F top binary_zero false))
    (neg FN _top_plain)
accumulator_top = λk. (λK FN. (λup. λacc. up (_top_bottom FN) binary_zero false acc)
        (_top_up (_top_plain_digits K _top_plain) (_top_negative_digits K FN)))
    ((λt. λsel. t (λa b c. sel a b)) (_wanted k)) (_top_magnitude (binary_shift_left binary_one k))

-- Rows by tables of multiples: for a long column, each activation x keeps
-- a table of m·|x| for the magnitudes m below 256, prepared for adding and
-- built as rows first ask for them, each from a smaller one: m·|x| is four
-- times ⌊m/4⌋·|x| plus a multiple of x already prepared. A weight is then
-- one addition of its entry, found by the four digits of its magnitude,
-- however many digits that has. A weight of 256 or more is read by its
-- digits instead. Below zero, x's table adds and subtracts the other way.
_staged_negated = λv. _staged v (λadd add_one subtract subtract_one f. f subtract add)
_table_three = λL a1 a2 a3 N. (λM. (λl0 l1 l2 l3. λk. k l0 l1 l2 l3) (L M) (L (a1 M)) (L (a2 M)) (L (a3 M))) (_digit0 N)
_table_two   = λL a1 a2 a3 N. (λM. (λc0 c1 c2 c3. λk. k c0 c1 c2 c3)
    (_table_three L a1 a2 a3 M) (_table_three L a1 a2 a3 (a1 M)) (_table_three L a1 a2 a3 (a2 M)) (_table_three L a1 a2 a3 (a3 M))) (_digit0 N)
_table_one   = λL a1 a2 a3 N. (λM. (λc0 c1 c2 c3. λk. k c0 c1 c2 c3)
    (_table_two L a1 a2 a3 M) (_table_two L a1 a2 a3 (a1 M)) (_table_two L a1 a2 a3 (a2 M)) (_table_two L a1 a2 a3 (a3 M))) (_digit0 N)
_table_of = λL a1 a2 a3. (λc0 c1 c2 c3. λk. k c0 c1 c2 c3)
    (_table_one L a1 a2 a3 _positive_end) (_table_one L a1 a2 a3 (a1 _positive_end))
    (_table_one L a1 a2 a3 (a2 _positive_end)) (_table_one L a1 a2 a3 (a3 _positive_end))
_table_nothing_three = (λL. λk. k L L L L) (λf. f (λx. x) (λx. x))
_table_nothing_two   = λk. k _table_nothing_three _table_nothing_three _table_nothing_three _table_nothing_three
_table_nothing_one   = λk. k _table_nothing_two _table_nothing_two _table_nothing_two _table_nothing_two
_table_nothing       = λk. k _table_nothing_one _table_nothing_one _table_nothing_one _table_nothing_one
-- A cell of a tabled vector: λc. c table prepared rest.
_table_zeros = fix (λz. λc. c _table_nothing _prepared_zero z)
accumulator_tabled_vector = fix (λself v. v _table_zeros (λx rest. (λp. (λT R. λc. c T p R)
      (x _table_nothing
         (λm. p (λa1 s1 E. E (λa2 s2 a3 s3 y. _table_of _stage a1 a2 a3)))
         (λm. p (λs1 a1 E. E (λs2 a2 s3 a3 y. _table_of _staged_negated a1 a2 a3))))
      (self rest))
  (accumulator_prepare x)))
-- The four digits of a magnitude as the choices that find its entry, or
-- big if it has more than eight bits: two bits at a time.
_table_choice0 = λc0 c1 c2 c3. c0
_table_choice1 = λc0 c1 c2 c3. c1
_table_choice2 = λc0 c1 c2 c3. c2
_table_choice3 = λc0 c1 c2 c3. c3
_table_pair = λn k. n (k _table_choice0 binary_zero)
    (λr. r (k _table_choice0 binary_zero) (λs. k _table_choice0 s) (λs. k _table_choice2 s))
    (λr. r (k _table_choice1 binary_zero) (λs. k _table_choice1 s) (λs. k _table_choice3 s))
_table_digits = λm small big. _table_pair m (λd0 r0. _table_pair r0 (λd1 r1. _table_pair r1 (λd2 r2.
    _table_pair r2 (λd3 r3. r3 (small d0 d1 d2 d3) (λr. big) (λr. big)))))
_table_weight = λw next. w (λV acc. V (λT p V2. next V2 acc))
    (λm. _table_digits m (λd0 d1 d2 d3. λV acc. V (λT p V2. next V2 (T d3 d2 d1 d0 _first acc)))
                         (λV acc. V (λT p V2. next V2 (_multiplier p w acc))))
    (λm. _table_digits m (λd0 d1 d2 d3. λV acc. V (λT p V2. next V2 (T d3 d2 d1 d0 _second acc)))
                         (λV acc. V (λT p V2. next V2 (_multiplier p w acc))))
_table_row = fix (λself row. row (λV acc. acc) (λw rest. _table_weight w (self rest)))
accumulator_tabled_row = λrow. (λcompiled cells. accumulator_value (compiled cells _positive_end)) (_table_row row)
accumulator_tabled_rows = λm. (λrows v. (λp. map (λr. r p) rows) (accumulator_tabled_vector v))
    (map accumulator_tabled_row m)
";

/// The definitions of the accumulator group, as the text of a
/// [definition file](crate::library::file).
#[must_use]
pub fn definitions() -> String {
    let mut text = String::from(
        "-- The accumulator: integers in base four for adding up many products.\n\
         -- Generated by components/integer/accumulator/generate.rs: there is no\n\
         -- file of this name; change the generator.\n\n",
    );
    text.push_str(REPRESENTATION);
    whole_operations(&mut text);
    text.push_str(CONVERSIONS);
    by_name(&mut text);
    staged(&mut text);
    text.push_str(PREPARATION);
    weights(&mut text);
    text.push_str(ROWS);
    text.push_str(PRODUCTS);
    super::digits::digit_rows(&mut text);
    text.push_str(super::lookup::LOOKUP_ROWS);
    super::ternary::ternary_rows(&mut text);
    text.push_str(APPLY);
    text
}

/// The product of a matrix held in any form with a vector.
const APPLY: &str = "
-- A matrix held in a form: the pair of the form's preparation and its
-- rows, each made by the form's row. Its product with a vector maps the
-- rows over one preparation of the vector, whatever the form: the whole
-- product of a form is this, given its preparation and its row mapped
-- over the matrix.
accumulator_apply = λm v. m (λprepare rows. (λp. map (λr. r p) rows) (prepare v))
";

/// One more, one less, the complement and a copy built of constructors.
fn whole_operations(text: &mut String) {
    let (positive, negative) = ("_positive_end", "_negative_end");
    let digit = |digit: usize, rest: &str| format!("(λr. {} {rest})", DIGITS[digit]);
    let increment = by_digit(
        "x",
        &format!("({} {positive})", DIGITS[1]),
        positive,
        &[digit(1, "r"), digit(2, "r"), digit(3, "r"), digit(0, "(self r)")],
    );
    let decrement = by_digit(
        "x",
        negative,
        &format!("({} {negative})", DIGITS[2]),
        &[digit(3, "(self r)"), digit(0, "r"), digit(1, "r"), digit(2, "r")],
    );
    let complement = by_digit(
        "x",
        negative,
        positive,
        &[digit(3, "(self r)"), digit(2, "(self r)"), digit(1, "(self r)"), digit(0, "(self r)")],
    );
    let copies: Vec<String> = (0..4).map(|place| digit(place, "(self r)")).collect();
    let _ = write!(
        text,
        "\n-- One more, one less and the complement (−x − 1), and a copy of an\n\
         -- accumulator whose digits were written in place: such a digit computes\n\
         -- the rest again each time it is taken apart, so a value read more than\n\
         -- once is copied first.\n\
         _increment  = fix (λself x. {increment})\n\
         _decrement  = fix (λself x. {decrement})\n\
         _complement = fix (λself x. {complement})\n\
         _copy       = fix (λself x. x _end {})\n",
        copies.join(" ")
    );
}

/// Adding and subtracting a natural number two bits at a time, for the
/// operations that take an integer by name. A carry is not a state: it is
/// added to the bits still to come, which costs a successor where it
/// happens. The end of the accumulator takes the rest of the number whole.
fn by_name(text: &mut String) {
    let leaf = |digit: usize, amount: usize, rest: &str, adding: bool| {
        let (result, carries) = if adding {
            ((digit + amount) % 4, digit + amount >= 4)
        } else {
            ((digit + 4 - amount) % 4, digit < amount)
        };
        let next = if carries { format!("binary_successor {rest}") } else { rest.to_owned() };
        let next = if carries { format!("({next})") } else { next };
        in_place(result, &format!("self {next} r"))
    };
    for adding in [true, false] {
        let digits: Vec<String> = (0..4)
            .map(|digit| {
                let pair = |low: usize| {
                    format!(
                        "(λn. n {} (λn2. {}) (λn2. {}))",
                        leaf(digit, low, "binary_zero", adding),
                        leaf(digit, low, "n2", adding),
                        leaf(digit, low + 2, "n2", adding)
                    )
                };
                format!("(λr. m ({} r)\n      {}\n      {})", DIGITS[digit], pair(0), pair(1))
            })
            .collect();
        let (name, negative, positive) = if adding {
            ("_add_bits", "_decrement (_from_natural m)", "_from_natural m")
        } else {
            (
                "_subtract_bits",
                "_complement (_from_natural m)",
                "_increment (_complement (_from_natural m))",
            )
        };
        let _ = write!(
            text,
            "\n{name} = fix (λself m acc. acc (λs. s ({negative}) ({positive}))\n    {})\n",
            digits.join("\n    ")
        );
    }
    text.push_str(
        "accumulator_add      = λacc x. x acc (λm. _add_bits m acc) (λm. _subtract_bits m acc)\n\
         accumulator_subtract = λacc x. x acc (λm. _subtract_bits m acc) (λm. _add_bits m acc)\n",
    );
}

/// A natural number in base four made into functions, one set a digit:
/// `_staged v` is `λf. f add add_one subtract subtract_one`, which add `v`
/// to an accumulator, `v + 1`, take `v` away and `v + 1`. Each function
/// knows its digit, and the carry is the choice of the function called on
/// the next digit, so adding costs one dispatch on the accumulator a digit
/// and stops where `v` does once the carry is gone.
fn staged(text: &mut String) {
    let branches = |digit: usize, carry: usize, adding: bool, plain: &str, carried: &str| {
        let branches: Vec<String> = (0..4)
            .map(|accumulated| {
                let (result, carries) = if adding {
                    let sum = accumulated + digit + carry;
                    (sum % 4, sum >= 4)
                } else {
                    let taken = digit + carry;
                    ((accumulated + 4 - taken) % 4, accumulated < taken)
                };
                let next = if carries { carried } else { plain };
                format!("(λr. {})", in_place(result, &format!("{next} r")))
            })
            .collect();
        branches.try_into().unwrap_or_else(|_| unreachable!("four digits"))
    };
    let cases: Vec<String> = (0..4)
        .map(|digit| {
            let add = by_digit("acc", "v", "decremented", &branches(digit, 0, true, "add", "add_one"));
            let add_one =
                by_digit("acc", "incremented", "v", &branches(digit, 1, true, "add", "add_one"));
            let subtract = by_digit(
                "acc",
                "negated",
                "complemented",
                &branches(digit, 0, false, "subtract", "subtract_one"),
            );
            let subtract_one = by_digit(
                "acc",
                "complemented",
                "negated_less_one",
                &branches(digit, 1, false, "subtract", "subtract_one"),
            );
            format!(
                "    (λr. (λincremented decremented complemented.\n          \
                 (λnegated negated_less_one rest. rest (λadd add_one subtract subtract_one f. f\n            \
                 (λacc. {add})\n            (λacc. {add_one})\n            (λacc. {subtract})\n            \
                 (λacc. {subtract_one})))\n          \
                 (_increment complemented) (_decrement complemented) (self r))\n        \
                 (_increment v) (_decrement v) (_complement v))"
            )
        })
        .collect();
    let _ = write!(
        text,
        "\n-- A natural number in base four as functions, a set a digit: _staged v\n\
         -- is λf. f add add_one subtract subtract_one, which add v, add v + 1,\n\
         -- take v away and take v + 1 away. Each knows its digit; the carry is\n\
         -- the choice of the function called on the next digit.\n\
         _staged = fix (λself v. v (λs f. f (λx. x) _increment (λx. x) _decrement)\n{})\n",
        cases.join("\n")
    );
}

/// The weights: a function per value below sixteen, trees that find it
/// four bits at a time, and the compiled step of a dense row.
fn weights(text: &mut String) {
    let shift = by_digit(
        "acc",
        &in_place(0, "op _positive_end"),
        &in_place(3, "op _negative_end"),
        &[0, 1, 2, 3].map(|digit| format!("(λr. {})", in_place(digit, "op r"))),
    );
    let _ = write!(
        text,
        "\n-- `op` applied from the second digit on: sixteen times what it adds.\n\
         _shift = λop acc. {shift}\n\n\
         -- acc + m·x for a natural m, read two bits a digit, where o1, o2 and o3\n\
         -- add x, 2x and 3x: a digit adds its multiple and moves one digit up.\n\
         _times = λo1 o2 o3. fix (λself m acc. m acc\n    \
         (λr. r acc (λr2. _shift (self r2) acc) (λr2. _shift (self r2) (o2 acc)))\n    \
         (λr. r (o1 acc) (λr2. _shift (self r2) (o1 acc)) (λr2. _shift (self r2) (o3 acc))))\n\n\
         -- A prepared x as λy acc. acc + x·y, for an integer y read by its digits.\n\
         _multiplier = λp. p (λa1 s1 E. E (λa2 s2 a3 s3 v.\n    \
         (λplus minus. λy acc. y acc (λm. plus m acc) (λm. minus m acc))\n    \
         (_times a1 a2 a3) (_times s1 s2 s3)))\n\n\
         -- A weight of value v below sixteen, as a function of a prepared\n\
         -- activation's fields and an accumulator.\n\
         _nothing = λa1 s1 E acc. acc\n"
    );
    for sign in Sign::ALL {
        for value in 1..16 {
            let _ = writeln!(
                text,
                "_{}_{value} = λa1 s1 E acc. {}",
                sign.name(),
                weight_body(value, sign, "acc")
            );
        }
    }
    text.push_str(
        "\n-- Bits above the first four are the same functions a place further up:\n\
         -- `_above_and_beyond op H` adds what op adds and sixteen times what H adds.\n\
         _above_and_beyond = λop H a1 s1 E acc. _shift (_shift (H a1 s1 E)) (op a1 s1 E acc)\n\
         _level_beyond     = λt shape general. general\n",
    );
    for sign in Sign::ALL {
        let name = sign.name();
        let operation = |value: usize| {
            if value == 0 { "_nothing".to_owned() } else { format!("_{name}_{value}") }
        };
        let body =
            tree("t", &[], &|value| format!("shape {}", operation(value)), &|value, bits| {
                format!("(λr. rest {} {bits})", operation(value))
            });
        let _ = write!(
            text,
            "_{name}_above = λlevel t shape general.\n    (λrest. {body})\n    \
             (λop u. level u (λH. shape (_above_and_beyond op H)) general)\n\
             _{name}_level_three = _{name}_above _level_beyond\n\
             _{name}_level_two   = _{name}_above _{name}_level_three\n\
             _{name}_level_one   = _{name}_above _{name}_level_two\n\
             _{name}_level_zero  = _{name}_above _{name}_level_one\n"
        );
    }
    text.push_str(
        "\n-- A weight by itself: what it adds, found once, as a function of a\n\
         -- prepared activation and an accumulator. Past sixteen bits its digits\n\
         -- are read as it is applied.\n\
         _weighed        = λop p acc. p op acc\n\
         _weight_general = λw p acc. _multiplier p w acc\n\
         accumulator_weight = λw. w (λp acc. acc)\n    \
         (λm. _plus_level_zero m _weighed (_weight_general w))\n    \
         (λm. _minus_level_zero m _weighed (_weight_general w))\n",
    );
    text.push_str(
        "\n-- In a dense row, bits four to fifteen of a weight add into a second\n\
         -- accumulator that counts sixteens, made when a weight first needs it;\n\
         -- past sixteen bits, the whole weight is read by its digits into the\n\
         -- first.\n\
         _no_high      = λnone some. none\n\
         _high         = λf P1. P1 (λnone some. some (f _positive_end)) (λQ none some. some (f Q))\n\
         _general_step = λnext w V P0 P1. V (λa1 s1 E V2. next V2\n    \
         (E (λa2 s2 a3 s3 x. w P0 (λm. _times a1 a2 a3 m P0) (λm. _times s1 s2 s3 m P0))) P1)\n",
    );
    for sign in Sign::ALL {
        for value in 0..16 {
            let body = if value == 0 { "P0".to_owned() } else { weight_body(value, sign, "P0") };
            let _ = writeln!(
                text,
                "_{}_{value}_step_and_above = λnext H V P0 P1. V (λa1 s1 E V2. next V2 ({body}) (_high (H a1 s1 E) P1))",
                sign.name()
            );
        }
        let name = sign.name();
        let _ = writeln!(
            text,
            "_{name}_beyond_four = λstep u whole next. _{name}_level_one u step (_general_step next whole)"
        );
    }
    let step = |value: usize, sign: Sign| {
        if value == 0 {
            "λV. V (λa1 s1 E V2. next V2)".to_owned()
        } else {
            format!("λV P0. V (λa1 s1 E V2. next V2 ({}))", weight_body(value, sign, "P0"))
        }
    };
    let compiled = |sign: Sign| {
        let name = sign.name();
        tree("m", &[], &|value| step(value, sign), &|value, bits| {
            format!("(λr. _{name}_beyond_four (_{name}_{value}_step_and_above next) {bits} w next)")
        })
    };
    let _ = write!(
        text,
        "\n-- A weight compiled into the step of a dense row: it takes the cell of\n\
         -- its activation and the accumulators, and goes on with the next step.\n\
         -- The steps of the values below sixteen are written in place.\n\
         _compile_weight = λw next. w (λV. V (λa1 s1 E V2. next V2))\n    \
         (λm. {})\n    (λm. {})\n",
        compiled(Sign::Plus),
        compiled(Sign::Minus)
    );
}
