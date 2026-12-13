//! The scalar operations: the leaves of the hierarchy, each computed by
//! plain arithmetic. `⟦x⟧_p` is `x` shifted right by `p` places and
//! rounded to the nearest, a half away from zero, or shifted left by `−p`
//! places for a negative `p`.

use crate::TokenId;
use crate::components::model::llama::tables::{GateTable, PowerTable};
use crate::components::model::llama::types::{
    FractionNumeral, Gates, PlacesNumeral, Powers, Rescaling,
};
use crate::components::model::llama::widths::{Fraction, Places};
use crate::evaluation::{Component, Constant, Evaluator, Owned, Passed};
use crate::number::{Integer, Natural};
use crate::typed::number::Binary;
use crate::typed::{List, Pair, Signed, Token};

/// `⟦x⟧_places`.
pub(super) fn shift_rounded(x: &Integer, places: Places) -> Integer {
    if places.0 >= 0 {
        x.shift_right_rounded(places.0.unsigned_abs())
    } else {
        x.shift_left(places.0.unsigned_abs())
    }
}

/// `model_llama_shift x p`: `⟦x⟧_p`.
pub struct Shift;

impl Component for Shift {
    const NAME: &'static str = "model_llama_shift";
    type Arguments = (Signed, PlacesNumeral);
    type Result = Signed;

    fn native<E: Evaluator>(_: &mut E, (x, places): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(shift_rounded(x, *places))
    }
}

/// `model_llama_multiply_add x y acc`: `acc + x · y`, the step of a dot
/// product. The sum is taken over and given back, not copied.
pub struct MultiplyAdd;

impl Component for MultiplyAdd {
    const NAME: &'static str = "model_llama_multiply_add";
    type Arguments = (Signed, Signed, Owned<Signed>);
    type Result = Signed;

    #[inline]
    fn native<E: Evaluator>(_: &mut E, (x, y, sum): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(sum + x * y)
    }
}

/// `integer_add x y`: `x + y`.
pub struct Add;

impl Component for Add {
    const NAME: &'static str = "integer_add";
    type Arguments = (Signed, Signed);
    type Result = Signed;

    #[inline]
    fn native<E: Evaluator>(_: &mut E, (x, y): Passed<'_, Self>) -> Result<Integer, E::Error> {
        Ok(x + y)
    }
}

/// `model_llama_rescale z r`: `⟦z · m⟧_s` for the rescaling `r` of the
/// multiplier `m` and the shift `s`.
pub struct Rescale;

impl Component for Rescale {
    const NAME: &'static str = "model_llama_rescale";
    type Arguments = (Signed, Rescaling);
    type Result = Signed;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        (z, rescaling): Passed<'_, Self>,
    ) -> Result<Integer, E::Error> {
        let product = z * Integer::from(rescaling.multiplier.clone());
        Ok(product.shift_right_rounded(rescaling.shift))
    }
}

/// `model_llama_scale c x p`: `⟦c · x⟧_p`.
pub struct Scale;

impl Component for Scale {
    const NAME: &'static str = "model_llama_scale";
    type Arguments = (Signed, Signed, PlacesNumeral);
    type Result = Signed;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        (c, x, places): Passed<'_, Self>,
    ) -> Result<Integer, E::Error> {
        Ok(shift_rounded(&(x * c), *places))
    }
}

/// `model_llama_reciprocal f d`: `round(2^f / d)`, a half up, for the
/// fraction `f`; zero for a divisor of zero.
pub struct Reciprocal;

impl Component for Reciprocal {
    const NAME: &'static str = "model_llama_reciprocal";
    type Arguments = (FractionNumeral, Binary);
    type Result = Binary;

    fn native<E: Evaluator>(
        _: &mut E,
        (fraction, divisor): Passed<'_, Self>,
    ) -> Result<Natural, E::Error> {
        Ok(reciprocal(divisor, *fraction))
    }
}

/// `round(2^f / divisor)`, a half up; zero for a divisor of zero.
fn reciprocal(divisor: &Natural, fraction: Fraction) -> Natural {
    if divisor.is_zero() {
        return Natural::zero();
    }
    let numerator = (Natural::one() << (u64::from(fraction.0) + 1)) + divisor;
    let (quotient, _) =
        numerator.divide(&(divisor << 1)).unwrap_or_else(|| unreachable!("not zero"));
    quotient
}

/// `binary_square_root n`: `⌊√n⌋`.
pub struct SquareRoot;

impl Component for SquareRoot {
    const NAME: &'static str = "binary_square_root";
    type Arguments = (Binary,);
    type Result = Binary;

    fn native<E: Evaluator>(_: &mut E, (n,): Passed<'_, Self>) -> Result<Natural, E::Error> {
        Ok(n.square_root())
    }
}

/// `model_llama_power d powers greatest z`: the weight of a score `z`
/// below the greatest, its distance `⟦greatest − z⟧_d` read in the table
/// of powers, zero past it.
pub struct Power;

impl Component for Power {
    const NAME: &'static str = "model_llama_power";
    type Arguments = (PlacesNumeral, Constant<Powers>, Signed, Signed);
    type Result = Binary;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        (places, powers, greatest, z): Passed<'_, Self>,
    ) -> Result<Natural, E::Error> {
        Ok(power(powers.value(), *places, greatest, z))
    }
}

/// The weight of `z` below `greatest`.
fn power(powers: &PowerTable, places: Places, greatest: &Integer, z: &Integer) -> Natural {
    powers.get(&shift_rounded(&(greatest - z), places).magnitude())
}

/// `model_llama_turn t angle a b`: the pair `(a, b)` turned by the angle
/// whose cosine and sine are `angle`, at the fraction `t`:
/// `(⟦a c − b s⟧_t, ⟦a s + b c⟧_t)`.
pub struct Turn;

impl Component for Turn {
    const NAME: &'static str = "model_llama_turn";
    type Arguments = (FractionNumeral, Pair<Signed, Signed>, Signed, Signed);
    type Result = Pair<Signed, Signed>;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        (fraction, (cosine, sine), a, b): Passed<'_, Self>,
    ) -> Result<(Integer, Integer), E::Error> {
        let places = u64::from(fraction.0);
        Ok((
            (a * cosine - b * sine).shift_right_rounded(places),
            (a * sine + b * cosine).shift_right_rounded(places),
        ))
    }
}

/// `model_llama_gate_unit gates h g u`: `⟦σ(g) · u⟧_h` for the gate
/// function `σ` of the table.
pub struct GateUnit;

impl Component for GateUnit {
    const NAME: &'static str = "model_llama_gate_unit";
    type Arguments = (Constant<Gates>, PlacesNumeral, Signed, Signed);
    type Result = Signed;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        (gates, places, g, u): Passed<'_, Self>,
    ) -> Result<Integer, E::Error> {
        Ok(gate_unit(gates.value(), *places, g, u))
    }
}

/// `⟦σ(g) · u⟧_places`.
fn gate_unit(gates: &GateTable, places: Places, g: &Integer, u: &Integer) -> Integer {
    shift_rounded(&(gates.get(g) * u), places)
}

/// `model_llama_squared_unit h g u`: `⟦max(g, 0)² · u⟧_h`, the gated unit
/// of the squared rectifier, as `BitNet` has it.
pub struct SquaredUnit;

impl Component for SquaredUnit {
    const NAME: &'static str = "model_llama_squared_unit";
    type Arguments = (PlacesNumeral, Signed, Signed);
    type Result = Signed;

    #[inline]
    fn native<E: Evaluator>(
        _: &mut E,
        (places, g, u): Passed<'_, Self>,
    ) -> Result<Integer, E::Error> {
        let rectified = g.clone().max(Integer::zero());
        Ok(shift_rounded(&(&rectified * &rectified * u), *places))
    }
}

/// `model_llama_choose logits`: the token of the first greatest logit.
pub struct Choose;

impl Component for Choose {
    const NAME: &'static str = "model_llama_choose";
    type Arguments = (List<Signed>,);
    type Result = Token;

    fn native<E: Evaluator>(_: &mut E, (logits,): Passed<'_, Self>) -> Result<TokenId, E::Error> {
        let (index, _) = logits
            .iter()
            .enumerate()
            .reduce(|best, next| if next.1 > best.1 { next } else { best })
            .expect("a logit for at least one token");
        Ok(TokenId::from_index(index).expect("a token's number within a u32"))
    }
}
