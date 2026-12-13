use lambda_reduce::{CollectionPolicy, Fuel, MachineOptions};
use proptest::prelude::*;

use super::*;
use crate::Components;
use crate::StandardLibrary;
use crate::library::Library;
use crate::number::Natural;
use crate::testing::FUEL;

/// The laws of growth of every group of the standard library.
fn growth_laws(components: &Components) -> Vec<Growth> {
    components.laws().iter().filter_map(|listed| listed.law.growth().cloned()).collect()
}

mod polynomials {
    use super::*;

    fn fit(first: u64, values: &[u64]) -> String {
        Polynomial::fit(first, values).map_or_else(|| "none".to_owned(), |found| found.to_string())
    }

    #[test]
    fn a_fit_finds_the_least_degree_and_the_exact_coefficients() {
        assert_eq!(fit(2, &[8, 8, 8]), "8");
        assert_eq!(fit(0, &[0, 0, 0, 0]), "0");
        assert_eq!(fit(2, &[50, 66, 82, 98]), "16k + 18");
        assert_eq!(fit(1, &[1, 2, 3, 4]), "k");
        assert_eq!(fit(0, &[10, 9, 8, 7]), "-k + 10");
        assert_eq!(fit(1, &[1, 3, 6, 10, 15]), "(k² + k) / 2");
        assert_eq!(fit(3, &[27, 64, 125, 216, 343, 512]), "k³");
        assert_eq!(fit(0, &[0, 1, 16, 81, 256, 625, 1296]), "k^4");
        assert_eq!(fit(1, &[2, 3, 5, 6, 8, 9, 11]), "none", "a staircase is no polynomial");
        // 14k² + 20k + 7, the beta-steps of squaring k ones by shift and add.
        let values: Vec<u64> = (2..=8).map(|k| 14 * k * k + 20 * k + 7).collect();
        let found = Polynomial::fit(2, &values).unwrap();
        assert_eq!((found.degree(), found.leading()), (2, (14, 1)));
        assert_eq!(found.to_string(), "14k² + 20k + 7");
        assert_eq!(found.at(100), Some(142_007));
    }

    #[test]
    fn a_fit_needs_two_values_beyond_those_that_determine_it() {
        assert_eq!(fit(0, &[]), "none");
        assert_eq!(fit(0, &[5]), "none");
        assert_eq!(fit(0, &[5, 5]), "none");
        assert_eq!(fit(0, &[5, 5, 5]), "5");
        // Three points determine a parabola and confirm no line.
        assert_eq!(fit(0, &[0, 1, 4]), "none");
        assert_eq!(fit(0, &[0, 1, 4, 9]), "none");
        assert_eq!(fit(0, &[0, 1, 4, 9, 16]), "k²");
    }

    #[test]
    fn a_fit_stops_at_the_maximum_degree() {
        let seventh: Vec<u64> = (0..20_u64).map(|k| k.pow(MAXIMUM_DEGREE + 1)).collect();
        assert_eq!(Polynomial::fit(0, &seventh), None);
        let sixth: Vec<u64> = (0..20_u64).map(|k| k.pow(MAXIMUM_DEGREE)).collect();
        assert_eq!(Polynomial::fit(0, &sixth).map(|found| found.degree()), Some(MAXIMUM_DEGREE));
        let doubling: Vec<u64> = (0..40).map(|k| 1 << k).collect();
        assert_eq!(Polynomial::fit(0, &doubling), None);
    }

    #[test]
    fn a_leading_coefficient_is_compared_with_its_band_exactly() {
        // (29k² + k) / 2: the leading coefficient is 14.5.
        let values: Vec<u64> = (0..8).map(|k| (29 * k * k + k) / 2).collect();
        let found = Polynomial::fit(0, &values).unwrap();
        assert_eq!(found.to_string(), "(29k² + k) / 2");
        assert_eq!(found.leading(), (29, 2));
        assert!(found.leading_within(&(14..=15)));
        assert!(!found.leading_within(&(15..=20)));
        assert!(!found.leading_within(&(10..=14)));
        assert_eq!(found.at(3), Some(132));
        assert_eq!(Polynomial::fit(1, &[1, 3, 6, 10, 15]).unwrap().leading(), (1, 2));
        // A constant is its own leading coefficient.
        let constant = Polynomial::fit(5, &[8, 8, 8, 8]).unwrap();
        assert!(constant.leading_within(&(8..=8)));
        assert!(!constant.leading_within(&(0..=7)));
    }

    proptest! {
        #[test]
        fn a_polynomial_is_found_again_from_its_values(
            coefficients in proptest::collection::vec(0_u64..1_000, 1..=5),
            first in 0_u64..40,
            extra in 2_usize..6,
        ) {
            let degree = coefficients.iter().rposition(|&coefficient| coefficient != 0);
            let count = degree.unwrap_or(0) + 1 + extra;
            let value = |k: u64| {
                coefficients.iter().rev().fold(0_u64, |sum, &coefficient| sum * k + coefficient)
            };
            let values: Vec<u64> = (first..first + count as u64).map(value).collect();
            let found = Polynomial::fit(first, &values).expect("a polynomial of low degree");
            prop_assert_eq!(found.degree() as usize, degree.unwrap_or(0));
            for k in [0, 1, 7, 1_000] {
                prop_assert_eq!(found.at(k), Some(i128::from(value(k))));
            }
        }
    }
}

mod patterns {
    use super::*;

    #[test]
    fn a_pattern_has_the_bits_its_name_says() {
        let number = |pattern: Pattern, size| pattern.natural(size);
        assert_eq!(number(Pattern::Ones, 4), Natural::from(0b1111_u64));
        assert_eq!(number(Pattern::Power, 4), Natural::from(0b1000_u64));
        assert_eq!(number(Pattern::Alternating, 4), Natural::from(0b1010_u64));
        assert_eq!(number(Pattern::Alternating, 5), Natural::from(0b10101_u64));
        for pattern in
            [Pattern::Ones, Pattern::Power, Pattern::Alternating, Pattern::Random(Seed(3))]
        {
            assert_eq!(number(pattern, 0), Natural::zero(), "{pattern}");
            assert_eq!(number(pattern, 1), Natural::one(), "{pattern}");
            for size in [2, 17, 64, 100] {
                assert_eq!(number(pattern, size).bit_length(), size, "{pattern}");
                assert_eq!(pattern.bits(size).len() as u64, size, "{pattern}");
            }
        }
        let input = Input { size: 3, pattern: Pattern::Ones };
        assert_eq!((input.bits(), input.natural()), (vec![true; 3], Natural::from(7_u64)));
    }

    #[test]
    fn random_bits_depend_on_the_seed_and_the_size_and_on_nothing_else() {
        let random = |seed, size| Pattern::Random(Seed(seed)).natural(size);
        assert_eq!(random(1, 64), random(1, 64));
        assert_ne!(random(1, 64), random(2, 64));
        // Each size draws afresh: the bits of 63 are not those of 64.
        assert_ne!(random(1, 64) >> 1, random(1, 63));
        // About half the bits are ones.
        let ones = Pattern::Random(Seed(1)).bits(1_000).iter().filter(|&&bit| bit).count();
        assert!((400..=600).contains(&ones), "{ones}");
    }

    #[test]
    fn a_pattern_is_written_with_its_size_k() {
        let names: Vec<String> =
            [Pattern::Ones, Pattern::Power, Pattern::Alternating, Pattern::Random(Seed(7))]
                .iter()
                .map(ToString::to_string)
                .collect();
        assert_eq!(names, ["ones(k)", "power(k)", "alternating(k)", "random(k, seed 7)"]);
    }
}

mod growth {
    use super::*;

    /// The successor on ones: a carry through every bit.
    fn successor(library: &StandardLibrary, shape: Shape) -> Growth {
        Growth {
            name: "binary_successor x".into(),
            workload: Workload::unary(library.components.natural.binary.successor()),
            patterns: vec![Pattern::Ones],
            sizes: 2..=12,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape,
        }
    }

    #[test]
    fn every_law_of_the_standard_library_holds() {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let laws = components.laws();
        assert!(laws.len() >= 5, "{} laws", laws.len());
        for kind in LawKind::ALL {
            assert!(laws.iter().any(|listed| listed.law.kind() == kind), "no {kind} law");
        }
        let failures: Vec<String> = laws
            .iter()
            .filter_map(|listed| listed.law.check(&mut library, FUEL).err())
            .map(|failure| failure.to_string())
            .collect();
        assert!(failures.is_empty(), "{failures:#?}");
    }

    #[test]
    fn every_band_of_the_standard_library_fails_a_cost_half_again_as_high() {
        // The top of a band is below one and a half times what the law's
        // machine measures: the leading coefficient of a polynomial, and
        // the cost per k^d at every size of a bounded law.
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let below_half_again = |top: u64, numerator: i128, denominator: i128| {
            2 * i128::from(top) * denominator < 3 * numerator
        };
        let mut loose = Vec::new();
        for law in growth_laws(&components) {
            let (degree, top) = match &law.shape {
                Shape::Polynomial { degree, leading } | Shape::Bounded { degree, leading } => {
                    (*degree, *leading.end())
                }
                Shape::Between { .. } => continue,
            };
            for series in law.measure(&mut library, FUEL).unwrap() {
                let steps = series.counts(law.unit);
                let holds = match law.shape {
                    Shape::Polynomial { .. } => {
                        let (numerator, denominator) =
                            Polynomial::fit(series.first, &steps).unwrap().leading();
                        below_half_again(top, numerator, denominator)
                    }
                    _ => (series.first..).zip(&steps).all(|(size, &cost)| {
                        below_half_again(top, i128::from(cost), i128::from(size).pow(degree))
                    }),
                };
                if !holds {
                    loose.push(format!("{} on {}", law.name, series.pattern));
                }
            }
        }
        assert!(loose.is_empty(), "{loose:#?}");
    }

    #[test]
    fn the_laws_hold_on_a_machine_that_shares_no_closed_subterm_and_collects_often() {
        // A law of work holds whenever the machine collects; a law of
        // memory counts what its own policy sees, and keeps it.
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let often =
            CollectionPolicy { minimum_objects: 64, growth_factor: 2, young_objects: usize::MAX };
        let failures: Vec<String> = growth_laws(&components)
            .into_iter()
            .map(|law| {
                let collection = match law.unit {
                    Unit::BetaSteps | Unit::Instructions | Unit::Thunks => often,
                    Unit::PeakSurvivors => law.machine.collection,
                };
                let machine = MachineOptions { share_closed_subterms: false, collection };
                Growth { machine, ..law }
            })
            .filter_map(|law| law.check(&mut library, FUEL).err())
            .map(|failure| failure.to_string())
            .collect();
        assert!(failures.is_empty(), "{failures:#?}");
    }

    #[test]
    fn the_beta_steps_of_a_law_do_not_depend_on_when_the_machine_collects() {
        let StandardLibrary { mut library, components } = StandardLibrary::new();
        let often =
            CollectionPolicy { minimum_objects: 16, growth_factor: 2, young_objects: usize::MAX };
        for law in growth_laws(&components) {
            let collected = Growth {
                machine: MachineOptions { collection: often, ..law.machine },
                ..law.clone()
            };
            let beta_steps = |law: &Growth, library: &mut Library| -> Vec<Vec<u64>> {
                let measured = law.measure(library, FUEL).unwrap();
                measured.iter().map(|series| series.counts(Unit::BetaSteps)).collect()
            };
            let usual = beta_steps(&law, &mut library);
            assert_eq!(usual, beta_steps(&collected, &mut library), "{}", law.name);
        }
    }

    #[test]
    fn a_law_that_claims_the_wrong_degree_or_band_fails_and_says_why() {
        let mut standard = StandardLibrary::new();
        let law = successor(&standard, Shape::Polynomial { degree: 1, leading: 4..=12 });
        assert_eq!(law.check(&mut standard.library, FUEL), Ok(()));

        let wrong = successor(&standard, Shape::Polynomial { degree: 2, leading: 4..=12 });
        let failure = wrong.check(&mut standard.library, FUEL).unwrap_err();
        assert_eq!(
            failure.to_string(),
            "the law `binary_successor x` does not hold: on ones(k) the beta-steps are 8k + 7, \
             of degree 1, not 2"
        );
        let wrong = successor(&standard, Shape::Polynomial { degree: 1, leading: 9..=12 });
        let failure = wrong.check(&mut standard.library, FUEL).unwrap_err();
        assert!(matches!(failure.kind, LawFailureKind::Leading { pattern: Pattern::Ones, .. }));
        assert_eq!(
            failure.to_string(),
            "the law `binary_successor x` does not hold: on ones(k) the beta-steps are 8k + 7, \
             whose leading coefficient is not between 9 and 12"
        );
        // On a power of two nothing carries: a constant.
        let power = Growth {
            patterns: vec![Pattern::Power],
            ..successor(&standard, Shape::Polynomial { degree: 0, leading: 1..=20 })
        };
        assert_eq!(power.check(&mut standard.library, FUEL), Ok(()));
    }

    #[test]
    fn a_law_counts_in_its_unit_on_its_machine() {
        let mut standard = StandardLibrary::new();
        // The successor on ones: 8k + 7 beta-steps, and some twenty
        // instructions a bit.
        let counted =
            |standard: &StandardLibrary, unit, shape| Growth { unit, ..successor(standard, shape) };
        let instructions = counted(
            &standard,
            Unit::Instructions,
            Shape::Polynomial { degree: 1, leading: 15..=30 },
        );
        assert_eq!(instructions.check(&mut standard.library, FUEL), Ok(()));
        // The default machine collects nothing in so small a run, and so
        // sees no memory at all; one that collects at every chance does.
        let memory = counted(
            &standard,
            Unit::PeakSurvivors,
            Shape::Polynomial { degree: 0, leading: 0..=0 },
        );
        assert_eq!(memory.check(&mut standard.library, FUEL), Ok(()));
        let machine =
            MachineOptions { collection: CollectionPolicy::STRESS, ..MachineOptions::DEFAULT };
        let collected = Growth { machine, ..memory };
        let failure = collected.check(&mut standard.library, FUEL).unwrap_err();
        assert!(
            failure.to_string().starts_with(
                "the law `binary_successor x` does not hold: on ones(k) the peak-survivors "
            ),
            "{failure}"
        );
        let survivors =
            collected.measure(&mut standard.library, FUEL).unwrap()[0].counts(Unit::PeakSurvivors);
        assert!(survivors.iter().all(|&count| count > 0), "{survivors:?}");
    }

    #[test]
    fn a_unit_is_named_and_read_back() {
        assert_eq!(Unit::NAMES, ["beta-steps", "instructions", "thunks", "peak-survivors"]);
        for unit in Unit::ALL {
            assert_eq!(unit.name().parse(), Ok(unit));
        }
        assert!("survivors".parse::<Unit>().is_err());
        let metrics = lambda_reduce::MachineMetrics {
            beta_steps: 1,
            instructions: 2,
            thunks_created: 3,
            thunks_forced: 30,
            peak_survivors: 4,
            ..lambda_reduce::MachineMetrics::default()
        };
        assert_eq!(Unit::ALL.map(|unit| unit.count(&metrics)), [1, 2, 3, 4]);
    }

    #[test]
    fn a_law_on_costs_that_are_no_polynomial_fails_as_such() {
        let mut standard = StandardLibrary::new();
        let law = Growth {
            name: "binary_multiply x x".into(),
            workload: Workload::diagonal(standard.components.natural.binary.multiply()),
            patterns: vec![Pattern::Random(Seed(1))],
            sizes: 2..=16,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 2, leading: 1..=20 },
        };
        let failure = law.check(&mut standard.library, FUEL).unwrap_err();
        let LawFailureKind::NotPolynomial { pattern, unit, counts } = &failure.kind else {
            panic!("{failure}");
        };
        assert_eq!(
            (*pattern, *unit, counts.len()),
            (Pattern::Random(Seed(1)), Unit::BetaSteps, 15)
        );
        assert!(failure.to_string().contains("are no polynomial in k of degree 6 or less"));
    }

    #[test]
    fn a_law_with_too_few_sizes_fails_before_anything_is_measured() {
        let mut standard = StandardLibrary::new();
        let law = Growth {
            sizes: 2..=4,
            ..successor(&standard, Shape::Polynomial { degree: 1, leading: 4..=12 })
        };
        let failure = law.check(&mut standard.library, FUEL).unwrap_err();
        assert_eq!(failure.kind, LawFailureKind::TooFewSizes { sizes: 3, needed: 4 });
        assert_eq!(
            failure.to_string(),
            "the law `binary_successor x` does not hold: it is measured at 3 size(s) and needs 4"
        );
        #[expect(clippy::reversed_empty_ranges, reason = "the empty range is the point")]
        let law = Growth {
            sizes: 5..=4,
            ..successor(
                &standard,
                Shape::Between { lowest: Pattern::Power, highest: Pattern::Ones },
            )
        };
        let failure = law.check(&mut standard.library, FUEL).unwrap_err();
        assert_eq!(failure.kind, LawFailureKind::TooFewSizes { sizes: 0, needed: 1 });
    }

    #[test]
    fn a_law_whose_term_runs_out_of_fuel_says_at_which_input() {
        let mut standard = StandardLibrary::new();
        let law = successor(&standard, Shape::Polynomial { degree: 1, leading: 4..=12 });
        let fuel = Fuel::steps(50);
        let failure = law.check(&mut standard.library, fuel).unwrap_err();
        let input = Input { size: 6, pattern: Pattern::Ones };
        assert_eq!(
            failure.kind,
            LawFailureKind::Unmeasured { input, error: crate::cost::CostError::OutOfFuel { fuel } }
        );
        assert!(
            failure
                .to_string()
                .starts_with("the law `binary_successor x` does not hold: at ones(k) with k = 6, ")
        );
    }

    #[test]
    fn a_shape_states_its_degree_and_band_or_the_patterns_around_it() {
        let linear = Shape::Polynomial { degree: 1, leading: 12..=20 };
        assert_eq!(linear.to_string(), "polynomial of degree 1, leading coefficient 12 to 20");
        let exact = Shape::Polynomial { degree: 2, leading: 3..=3 };
        assert_eq!(exact.to_string(), "polynomial of degree 2, leading coefficient 3");
        let between = Shape::Between { lowest: Pattern::Power, highest: Pattern::Random(Seed(7)) };
        assert_eq!(between.to_string(), "between power(k) and random(k, seed 7)");
        let bounded = |degree, leading| Shape::Bounded { degree, leading }.to_string();
        assert_eq!(bounded(0, 4..=40), "between 4 and 40");
        assert_eq!(bounded(1, 8..=30), "between 8k and 30k");
        assert_eq!(bounded(2, 10..=30), "between 10k^2 and 30k^2");
    }

    #[test]
    fn a_bounded_law_holds_between_two_multiples_of_a_power_of_the_size() {
        let mut standard = StandardLibrary::new();
        // 8k + 7 on ones: between 8k and 12k from k = 2 on.
        let law = successor(&standard, Shape::Bounded { degree: 1, leading: 8..=12 });
        assert_eq!(law.check(&mut standard.library, FUEL), Ok(()));
        // Not between 9k and 12k: at k = 8, 71 is below 72.
        let tight = Growth {
            sizes: 2..=12,
            ..successor(&standard, Shape::Bounded { degree: 1, leading: 9..=12 })
        };
        let failure = tight.check(&mut standard.library, FUEL).unwrap_err();
        let input = Input { size: 8, pattern: Pattern::Ones };
        let unit = Unit::BetaSteps;
        let kind = LawFailureKind::Outside { input, unit, count: 71, lowest: 72, highest: 96 };
        assert_eq!(failure.kind, kind);
        assert_eq!(
            failure.to_string(),
            "the law `binary_successor x` does not hold: on ones(k) with k = 8 the beta-steps \
             are 71, outside 72 to 96"
        );
        // A linear cost is no quadratic one from below.
        let quadratic = successor(&standard, Shape::Bounded { degree: 2, leading: 1..=10 });
        assert!(quadratic.check(&mut standard.library, FUEL).is_err());
    }

    #[test]
    fn an_input_outside_the_bounds_of_its_patterns_is_reported() {
        let mut standard = StandardLibrary::new();
        let between = |standard: &StandardLibrary, lowest, highest| Growth {
            patterns: vec![Pattern::Alternating, Pattern::Random(Seed(5))],
            ..successor(standard, Shape::Between { lowest, highest })
        };
        let law = between(&standard, Pattern::Power, Pattern::Ones);
        assert_eq!(law.check(&mut standard.library, FUEL), Ok(()));
        let backwards = between(&standard, Pattern::Ones, Pattern::Power);
        let failure = backwards.check(&mut standard.library, FUEL).unwrap_err();
        let LawFailureKind::Outside { input, count, lowest, highest, .. } = failure.kind else {
            panic!("{failure}");
        };
        assert_eq!(input, Input { size: 2, pattern: Pattern::Alternating });
        assert!(lowest > highest, "{lowest} and {highest}");
        assert!(count < lowest || count > highest);
    }
}

mod closed_forms {
    use super::*;

    #[test]
    fn the_closed_forms_of_the_standard_library_are_those_in_the_documentation() {
        let forms = ClosedForms::standard().unwrap();
        assert_eq!(
            forms.to_string(),
            include_str!("closed_forms.md"),
            "regenerate with `cargo run -p lambda-library --example cost_table closed-forms > \
             crates/library/src/cost/law/closed_forms.md` and say why the numbers moved"
        );
        assert_eq!(forms.machines(), [MachineOptions::DEFAULT]);
    }

    #[test]
    fn only_the_polynomial_laws_have_closed_forms_one_per_pattern() {
        let StandardLibrary { components, .. } = StandardLibrary::new();
        let laws = growth_laws(&components);
        let polynomial = laws
            .iter()
            .filter(|law| matches!(law.shape, Shape::Polynomial { .. }))
            .map(|law| law.patterns.len())
            .sum::<usize>();
        let forms = ClosedForms::standard().unwrap();
        assert_eq!(forms.forms().len(), polynomial);
        assert!(laws.iter().any(|law| matches!(law.shape, Shape::Between { .. })));
        let add = forms.forms().iter().find(|form| form.law == "binary_add x x (2k bits)").unwrap();
        assert_eq!(
            (add.law.as_str(), add.pattern, add.sizes.clone()),
            ("binary_add x x (2k bits)", Pattern::Ones, 1..=12)
        );
        assert_eq!(add.beta_steps.as_ref().map(Polynomial::degree), Some(1));
    }
}

mod sharing {
    use super::*;

    /// `binary_multiply n n`, written once and bound, or written twice.
    fn pair(library: &mut Library, at_least_percent: u64) -> SharingPair {
        library.define("square_bound", "λn. (λs. binary_add s s) (binary_multiply n n)").unwrap();
        library
            .define("square_twice", "λn. binary_add (binary_multiply n n) (binary_multiply n n)")
            .unwrap();
        let applied = |name: &'static str| {
            Workload::new(move |library: &mut Library, input: Input| {
                let function = library.lookup(name).expect("defined above");
                let number = library.encode::<crate::typed::number::Binary>(&input.natural());
                library.store_mut().app(function, number.term())
            })
        };
        SharingPair {
            rule: "a repeated open subterm is computed once only when it is bound".into(),
            unshared: applied("square_twice"),
            shared: applied("square_bound"),
            input: Input { size: 24, pattern: Pattern::Alternating },
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            at_least_percent,
        }
    }

    #[test]
    fn a_repeated_open_subterm_is_computed_twice() {
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let gap = pair(&mut library, 180).check(&mut library, FUEL).unwrap();
        assert!(gap.unshared > gap.shared, "{gap:?}");
    }

    #[test]
    fn a_pair_whose_gap_has_closed_fails_and_asks_for_a_second_look() {
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let pair = pair(&mut library, 250);
        let failure = pair.check(&mut library, FUEL).unwrap_err();
        let LawFailureKind::Shared {
            unit: Unit::BetaSteps,
            unshared,
            shared,
            at_least_percent: 250,
        } = failure.kind
        else {
            panic!("{failure}");
        };
        assert!(unshared * 100 < shared * 250);
        assert!(failure.to_string().ends_with("deserve another look"), "{failure}");
    }

    #[test]
    fn a_pair_counts_in_its_unit_on_its_machine() {
        let StandardLibrary { mut library, .. } = StandardLibrary::new();
        let in_beta_steps = pair(&mut library, 180);
        let in_instructions = SharingPair { unit: Unit::Instructions, ..in_beta_steps.clone() };
        let steps = in_beta_steps.check(&mut library, FUEL).unwrap();
        let instructions = in_instructions.check(&mut library, FUEL).unwrap();
        assert!(instructions.shared > steps.shared, "{instructions:?} against {steps:?}");
        assert!(instructions.unshared > instructions.shared, "{instructions:?}");
        // Asked for more than it repeats, it fails and says in what.
        let greedy = SharingPair { at_least_percent: 1_000, ..in_instructions };
        let failure = greedy.check(&mut library, FUEL).unwrap_err();
        assert!(matches!(failure.kind, LawFailureKind::Shared { unit: Unit::Instructions, .. }));
        assert!(
            failure.to_string().contains(" instructions, less than 1000% of the "),
            "{failure}"
        );
    }
}

mod listing {
    use super::*;

    /// A law of the successor, under a name, on the given patterns.
    fn law(library: &StandardLibrary, name: &'static str, patterns: &[Pattern]) -> Law {
        Law::Growth(Growth {
            name: name.into(),
            workload: Workload::unary(library.components.natural.binary.successor()),
            patterns: patterns.to_vec(),
            sizes: 2..=12,
            unit: Unit::BetaSteps,
            machine: MachineOptions::DEFAULT,
            shape: Shape::Polynomial { degree: 0, leading: 1..=1 },
        })
    }

    #[test]
    fn laws_that_share_a_name_are_keyed_by_their_first_pattern_and_then_counted() {
        let library = StandardLibrary::new();
        let laws = vec![
            law(&library, "alone", &[Pattern::Ones]),
            law(&library, "split", &[Pattern::Ones]),
            law(&library, "split", &[Pattern::Power, Pattern::Ones]),
            law(&library, "twice", &[Pattern::Alternating]),
            law(&library, "twice", &[Pattern::Alternating, Pattern::Power]),
            law(&library, "without inputs", &[]),
            law(&library, "without inputs", &[]),
        ];
        let listed = ListedLaw::list("family", "group", laws);
        let keys: Vec<&str> = listed.iter().map(|listed| listed.key.as_str()).collect();
        assert_eq!(
            keys,
            [
                "alone",
                "split on ones(k)",
                "split on power(k)",
                "twice on alternating(k) #1",
                "twice on alternating(k) #2",
                "without inputs #1",
                "without inputs #2",
            ]
        );
        assert!(listed.iter().all(|listed| (listed.family, listed.group) == ("family", "group")));
    }

    #[test]
    fn every_law_of_the_standard_library_has_a_key_of_its_own_in_a_listed_group() {
        let StandardLibrary { components, .. } = StandardLibrary::new();
        let groups: Vec<(&str, &str)> =
            components.listing().iter().map(|group| (group.family, group.group)).collect();
        let laws = components.laws();
        let mut keys = std::collections::HashSet::new();
        for listed in &laws {
            assert!(groups.contains(&(listed.family, listed.group)), "{listed:?}");
            assert!(keys.insert((listed.group, listed.key.as_str())), "{} twice", listed.key);
            assert!(listed.key.starts_with(listed.law.name()), "{}", listed.key);
        }
        // The laws come group by group, in the order of the listing.
        let mut order: Vec<(&str, &str)> =
            laws.iter().map(|listed| (listed.family, listed.group)).collect();
        order.dedup();
        assert!(order.windows(2).all(|pair| {
            let position = |group| groups.iter().position(|listed| *listed == group);
            position(pair[0]) < position(pair[1])
        }));
    }

    #[test]
    fn a_kind_of_law_is_named_and_read_back() {
        for kind in LawKind::ALL {
            assert_eq!(kind.name().parse(), Ok(kind));
        }
        assert_eq!(LawKind::NAMES, ["growth", "sharing"]);
        assert!("closed".parse::<LawKind>().is_err());
    }

    #[test]
    fn a_law_of_either_kind_says_what_it_counts_on_what_input() {
        let library = StandardLibrary::new();
        let growth = law(&library, "successor", &[Pattern::Ones, Pattern::Power]);
        assert_eq!(growth.kind(), LawKind::Growth);
        assert_eq!(
            (growth.patterns(), growth.sizes()),
            (&[Pattern::Ones, Pattern::Power][..], 2..=12)
        );
        assert_eq!(growth.statement(), "polynomial of degree 0, leading coefficient 1");
        assert!(growth.growth().is_some());
        let workload = Workload::unary(library.components.natural.binary.successor());
        let pair = Law::from(SharingPair {
            rule: "a rule".into(),
            unshared: workload.clone(),
            shared: workload,
            input: Input { size: 5, pattern: Pattern::Power },
            unit: Unit::Thunks,
            machine: MachineOptions::DEFAULT,
            at_least_percent: 100,
        });
        assert_eq!(
            (pair.kind(), pair.name(), pair.unit()),
            (LawKind::Sharing, "a rule", Unit::Thunks)
        );
        assert_eq!((pair.patterns(), pair.sizes()), (&[Pattern::Power][..], 5..=5));
        assert_eq!(
            pair.statement(),
            "the form against the rule takes at least 100% of the thunks of the form that follows it"
        );
        assert_eq!(pair.growth().map(|growth| growth.unit), None);
        let mut library = library.library;
        assert_eq!(pair.check(&mut library, FUEL), Ok(()), "a form is as dear as itself");
    }
}
