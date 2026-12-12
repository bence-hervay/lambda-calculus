use super::*;

fn beta_steps(source: &str, share_closed_subterms: bool) -> u64 {
    let mut store = TermStore::new();
    let term = parse(&mut store, source);
    let config = MachineConfig { share_closed_subterms, ..MachineConfig::default() };
    let reduction = Normalizer { config }.reduce(&mut store, term, Fuel::steps(1_000_000));
    assert_eq!(reduction.outcome, Outcome::Finished);
    reduction.metrics.beta_steps
}

#[test]
fn a_shared_argument_is_evaluated_once() {
    // Normal order needs four steps here, because it copies `I I`.
    let source = format!("(λx. x x) ({IDENTITY} {IDENTITY})");
    assert_eq!(beta_steps(&source, false), 3);
    assert_eq!(beta_steps(&source, true), 3);
}

#[test]
fn an_argument_used_many_times_still_costs_one_evaluation() {
    let expensive = format!("({} {})", church(8), church(2));
    let once = beta_steps(&format!("(λx. p x) {expensive}"), false);
    let four_times = beta_steps(&format!("(λx. p x x x x) {expensive}"), false);
    assert_eq!(once, four_times);
}

#[test]
fn closed_subterms_are_shared_only_when_asked() {
    // The same closed computation appears twice, not passed as an argument.
    let closed = format!("({IDENTITY} {IDENTITY} {IDENTITY})");
    let source = format!("λz. z {closed} {closed}");
    assert_eq!(beta_steps(&source, false), 4);
    assert_eq!(beta_steps(&source, true), 2);
}

#[test]
fn a_closed_subterm_inside_a_loop_is_computed_once() {
    // `sixteen` is rebuilt on each of the eight iterations unless shared.
    let sixteen = format!("({} {})", church(4), church(2));
    let source = format!("{} (λacc. {sixteen} p acc) q", church(8));
    let plain = beta_steps(&source, false);
    let shared = beta_steps(&source, true);
    assert!(shared < plain, "sharing must save work: {shared} vs {plain}");
}

#[test]
fn a_normal_form_shared_under_binders_is_read_back_once() {
    // The body normalises `x` at two different depths; the second time
    // must reuse the first result rather than recompute it.
    let mut store = TermStore::new();
    let work = format!("({} (λw. w) a)", church(64));
    let term = parse(&mut store, &format!("λa. (λx. p x (λb. x)) {work}"));
    let reduction = normalize(&mut store, term, Fuel::UNLIMITED);
    let expected = parse(&mut store, "λa. p a (λb. a)");
    assert_eq!(reduction.term, expected);
    assert!(reduction.metrics.beta_steps < 80, "{:?}", reduction.metrics);
}

#[test]
fn metrics_describe_the_run() {
    let mut store = TermStore::new();
    let term = parse(&mut store, &format!("(λx. x x) ({IDENTITY} {IDENTITY})"));
    let config = MachineConfig { share_closed_subterms: false, ..MachineConfig::default() };
    let reduction = Normalizer { config }.reduce(&mut store, term, Fuel::UNLIMITED);
    let metrics = reduction.metrics;
    assert_eq!(metrics.beta_steps, 3);
    assert_eq!(metrics.thunks_created, 1, "only `I I` needs suspending");
    assert_eq!(metrics.thunks_forced, 1);
    assert!(metrics.instructions >= metrics.beta_steps);
    assert_eq!(metrics.collections, 0);
}
