//! Rows by tables of digits: the text of `accumulator_digit_rows`.
//!
//! A weight's magnitude is read as two signed digits of six bits, each
//! from −32 to 32, and every activation keeps a table of its multiples by
//! the magnitudes 0 to 32. The reading of a digit is a trie of its six
//! bits written out here, so that each of its leaves names the entry the
//! digit adds, the sign it adds it with, and whether it borrows from the
//! digit above.

use std::fmt::Write;

/// The bits of a digit.
const DIGIT_BITS: u32 = 6;

/// The largest magnitude of a digit, and the largest entry of a table.
const HALF: u32 = 1 << (DIGIT_BITS - 1);

/// The four choices of a level of a table, as the tabled rows name them.
const CHOICES: [&str; 4] = ["_table_choice0", "_table_choice1", "_table_choice2", "_table_choice3"];

/// The path to the entry of `magnitude` in a table: three choices of four,
/// the first of the entries below sixteen, those below thirty-two and the
/// one of thirty-two.
fn path(magnitude: u32) -> String {
    let choices = if magnitude == HALF {
        [2, 0, 0]
    } else {
        [magnitude >> 4, (magnitude >> 2) & 3, magnitude & 3]
    };
    choices.map(|choice| CHOICES[choice as usize]).join(" ")
}

/// The leaf of the trie for the six bits `value`, followed by `rest`: the
/// sign of the digit, the path to its entry, and what is left to read. A
/// value past thirty-two is the digit `value − 64`, which adds one to
/// what is left.
fn leaf(value: u32, rest: &str) -> String {
    if value > HALF {
        format!("k _digits_minus {} (binary_successor {rest})", path((1 << DIGIT_BITS) - value))
    } else if value == 0 {
        format!("k _digits_none {} {rest}", path(0))
    } else {
        format!("k _digits_plus {} {rest}", path(value))
    }
}

/// The trie below `bits` bits read, whose value is `value`, reading `from`.
fn trie(bits: u32, value: u32, from: &str) -> String {
    if bits == DIGIT_BITS {
        return leaf(value, from);
    }
    format!(
        "{from} ({}) (λr. {}) (λr. {})",
        leaf(value, "binary_zero"),
        trie(bits + 1, value, "r"),
        trie(bits + 1, value + (1 << bits), "r")
    )
}

/// The step of a weight of either sign whose digits have the signs
/// `signs`: the table of a digit is the adding one where the digit and the
/// weight agree in sign, and the subtracting one where they do not.
fn step(negative: bool, signs: [char; 2]) -> String {
    let added: Vec<String> = signs
        .iter()
        .enumerate()
        .map(|(place, sign)| {
            let table = match (*sign, negative) {
                ('+', false) | ('-', true) => "A",
                ('+', true) | ('-', false) => "S",
                _ => return format!("P{place}"),
            };
            format!("({table} a{place} b{place} c{place} P{place})")
        })
        .collect();
    format!("(λV P0 P1. V (λA S V2. next V2 {}))", added.join(" "))
}

/// The steps of a weight of either sign, chosen by the signs of its digits.
fn steps(negative: bool) -> String {
    let by_second = |first: char| {
        let [plus, minus, none] = ['+', '-', '0'].map(|second| step(negative, [first, second]));
        format!("(S1 {plus} {minus} {none})")
    };
    format!(
        "(λS0 a0 b0 c0 S1 a1 b1 c1. S0 {} {} {})",
        by_second('+'),
        by_second('-'),
        by_second('0')
    )
}

/// The definitions of the tables of digits and of `accumulator_digit_rows`.
pub(super) fn digit_rows(text: &mut String) {
    text.push_str(
        "
-- Rows by tables of digits: a weight's magnitude is two signed digits of
-- six bits, d0 + 64·d1 with each digit from −32 to 32, and each activation
-- keeps a table of its multiples by the magnitudes 0 to 32, built as rows
-- first ask for them. A table is kept twice, as the entries prepared for
-- adding and for subtracting, so that a weight is at most two additions of
-- entries, one into an accumulator of units and one into an accumulator of
-- sixty-fours, found by three choices each; the spare place of the top of a
-- table keeps the activation prepared, and a weight of 2081 or more is read
-- by its digits into the first accumulator instead.
_digits_pair  = λA S s. s A S
_digits_split = λS0 S1 S2 S3 k. (λA0 A1 A2 A3 B0 B1 B2 B3. k (λc. c A0 A1 A2 A3) (λc. c B0 B1 B2 B3))
    (S0 _first) (S1 _first) (S2 _first) (S3 _first) (S0 _second) (S1 _second) (S2 _second) (S3 _second)
_digits_three = λL a1 a2 a3 N k. (λM. _digits_split (L M) (L (a1 M)) (L (a2 M)) (L (a3 M)) k) (_digit0 N)
_digits_two   = λL a1 a2 a3 N k. (λM. _digits_split (_digits_three L a1 a2 a3 M _digits_pair)
    (_digits_three L a1 a2 a3 (a1 M) _digits_pair) (_digits_three L a1 a2 a3 (a2 M) _digits_pair)
    (_digits_three L a1 a2 a3 (a3 M) _digits_pair) k) (_digit0 N)
-- Thirty-two is found by any choices below its own.
_digits_spread = λE. (λT. λc. c T T T T) (λc. c E E E E)
_digits_of = λL a1 a2 a3 p. (λH0 H1 E. (λA0 A1 AE B0 B1 BE. λk. k (λc. c A0 A1 AE p) (λc. c B0 B1 BE p))
      (H0 _first) (H1 _first) (_digits_spread (E _first)) (H0 _second) (H1 _second) (_digits_spread (E _second)))
    (_digits_two L a1 a2 a3 _positive_end _digits_pair) (_digits_two L a1 a2 a3 (a1 _positive_end) _digits_pair)
    (L (_digit0 (_digit0 (a2 _positive_end))))
_digits_identity_three = (λI. λc. c I I I I) (λx. x)
_digits_identity_two   = λc. c _digits_identity_three _digits_identity_three _digits_identity_three _digits_identity_three
_digits_nothing = λp. (λT. λk. k T T) (λc. c _digits_identity_two _digits_identity_two _digits_identity_two p)
-- A cell of a vector of tables: λc. c adding subtracting rest.
_digits_zeros = _digits_nothing _prepared_zero (λA S. fix (λz. λc. c A S z))
accumulator_digit_vector = fix (λself v. v _digits_zeros (λx rest. (λp. (λR. x (_digits_nothing p)
      (λm. p (λa1 s1 E. E (λa2 s2 a3 s3 y. _digits_of _stage a1 a2 a3 p)))
      (λm. p (λs1 a1 E. E (λs2 a2 s3 a3 y. _digits_of _staged_negated a1 a2 a3 p)))
      (λA S. λc. c A S R)) (self rest)) (accumulator_prepare x)))
_digits_plus  = λplus minus none. plus
_digits_minus = λplus minus none. minus
_digits_none  = λplus minus none. none
",
    );
    let big = "(λV P0 P1. V (λA S V2. next V2 (_multiplier (A _table_choice3) w P0) P1))";
    let _ = write!(
        text,
        "-- One digit, read six bits at a time: k sign choice choice choice rest.\n\
         _digits_read = λn k. {}\n\
         -- The two digits of a magnitude, or big if it has more.\n\
         _digits_two_digits = λm small big. _digits_read m (λS0 a0 b0 c0 r0. _digits_read r0\n    \
         (λS1 a1 b1 c1 r1. r1 (small S0 a0 b0 c0 S1 a1 b1 c1) (λr. big) (λr. big)))\n\
         _digits_weight = λw next. w (λV P0 P1. V (λA S V2. next V2 P0 P1))\n    \
         (λm. _digits_two_digits m {} {big})\n    \
         (λm. _digits_two_digits m {} {big})\n",
        trie(0, 0, "n"),
        steps(false),
        steps(true)
    );
    text.push_str(
        "_digits_end = λV P0 P1. integer_add (accumulator_value P0) (accumulator_value (_digit0 (_digit0 (_digit0 P1))))
_digits_row = fix (λself row. row _digits_end (λw rest. _digits_weight w (self rest)))
accumulator_digit_row = λrow. (λcompiled cells. compiled cells _positive_end _positive_end) (_digits_row row)
accumulator_digit_rows = λm. (λrows v. (λp. map (λr. r p) rows) (accumulator_digit_vector v))
    (map accumulator_digit_row m)
",
    );
}
