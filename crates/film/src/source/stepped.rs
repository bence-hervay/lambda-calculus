//! A term reduced by the stepper, a beta-step at a time, every state kept.

use lambda_reduce::{Step, Stepper, Strategy};
use lambda_syntax::named::Definitions;
use lambda_syntax::named::{ParseOptions, parse_with};
use lambda_term::{Node, TermId, TermStore, TermTable};

use super::SourceError;
use crate::picture::{Label, Labelling, Occurrences, Paint, first_occurrence, occurrences_count};
use crate::storyboard::MarkRule;

/// The most beta-steps a stepped reduction takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StepLimit(u64);

impl StepLimit {
    /// Ten thousand: a film shows a stepped reduction a step at a time.
    pub const DEFAULT: Self = Self(10_000);

    /// At most `steps` beta-steps.
    #[must_use]
    pub const fn steps(steps: u64) -> Self {
        Self(steps)
    }

    /// The beta-steps.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// A term and the states the stepper takes it through, kept as far as
/// they have been asked for.
pub struct SteppedTerm {
    store: TermStore,
    stepper: Stepper,
    /// The state after each number of steps.
    states: Vec<TermId>,
    /// The step from each state to the next.
    steps: Vec<Step>,
    finished: bool,
    limit: StepLimit,
    counts: TermTable<u64>,
    /// The left column of the redex of each step, in the state before it.
    columns: Vec<Option<u64>>,
}

impl std::fmt::Debug for SteppedTerm {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SteppedTerm")
            .field("strategy", &self.stepper.strategy())
            .field("states", &self.states.len())
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

/// Reads `text` as named text with `definitions` into `store`.
///
/// # Errors
///
/// Fails on text that is not a term, with the message and the place.
pub fn read_term(
    text: &str,
    store: &mut TermStore,
    definitions: &dyn Definitions,
) -> Result<TermId, SourceError> {
    let options = ParseOptions { free_variables: &[], definitions };
    parse_with(text, store, options)
        .map_err(|error| SourceError::Syntax { text: text.to_owned(), message: error.to_string() })
}

impl SteppedTerm {
    /// The term `text`, read with `definitions` into `store`, which holds
    /// what they stand for, reduced in `strategy`'s order, at most `limit`
    /// steps.
    ///
    /// # Errors
    ///
    /// Fails if the text is not a term.
    pub fn new(
        text: &str,
        mut store: TermStore,
        definitions: &dyn Definitions,
        strategy: Strategy,
        limit: StepLimit,
    ) -> Result<Self, SourceError> {
        let term = read_term(text, &mut store, definitions)?;
        Ok(Self::of(store, term, strategy, limit))
    }

    /// The term `term` of `store` reduced in `strategy`'s order, at most
    /// `limit` steps.
    #[must_use]
    pub fn of(store: TermStore, term: TermId, strategy: Strategy, limit: StepLimit) -> Self {
        Self {
            store,
            stepper: Stepper::new(strategy),
            states: vec![term],
            steps: Vec::new(),
            finished: false,
            limit,
            counts: TermTable::new(),
            columns: Vec::new(),
        }
    }

    /// The store the states are in.
    #[must_use]
    pub fn store(&self) -> &TermStore {
        &self.store
    }

    /// Reads another term into the same store, for a mark.
    ///
    /// # Errors
    ///
    /// Fails if the text is not a term.
    pub fn read(
        &mut self,
        text: &str,
        definitions: &dyn Definitions,
    ) -> Result<TermId, SourceError> {
        read_term(text, &mut self.store, definitions)
    }

    /// Takes steps until state `state` exists or the normal form is
    /// reached.
    ///
    /// # Errors
    ///
    /// Fails if that takes more steps than the limit, or a step fails.
    pub fn reach(&mut self, state: u64) -> Result<(), SourceError> {
        while !self.finished && (self.states.len() as u64) <= state {
            if self.steps.len() as u64 >= self.limit.get() {
                return Err(SourceError::TooManySteps { limit: self.limit });
            }
            let current = *self.states.last().expect("the first state is there");
            match self.stepper.step(&mut self.store, current) {
                Ok(Some(step)) => {
                    self.states.push(step.term);
                    self.steps.push(step);
                }
                Ok(None) => self.finished = true,
                Err(error) => return Err(SourceError::Step(error.to_string())),
            }
        }
        Ok(())
    }

    /// The number of beta-steps to the normal form.
    ///
    /// # Errors
    ///
    /// Fails if that is more than the limit, or a step fails.
    pub fn total(&mut self) -> Result<u64, SourceError> {
        self.reach(u64::MAX)?;
        Ok(self.steps.len() as u64)
    }

    /// The state after `state` steps, or the normal form if that comes
    /// sooner; [`reach`](Self::reach) it first.
    #[must_use]
    pub fn state(&self, state: u64) -> TermId {
        let index = usize::try_from(state).unwrap_or(usize::MAX).min(self.states.len() - 1);
        self.states[index]
    }

    /// The step from state `state` to the next, if it has been
    /// [reached](Self::reach) and the state is not the normal form.
    #[must_use]
    pub fn step(&self, state: u64) -> Option<&Step> {
        self.steps.get(usize::try_from(state).ok()?)
    }

    /// The left column of the redex of step `step` in the state before it.
    fn column(&mut self, step: usize) -> u64 {
        if self.columns.len() <= step {
            self.columns.resize(step + 1, None);
        }
        if let Some(column) = self.columns[step] {
            return column;
        }
        let before = self.states[step];
        let redex = self.steps[step].redex;
        // The stepper contracts the leftmost of the redexes its order
        // allows, and an earlier occurrence of the same redex would be one:
        // for the strategies that reduce everywhere, the first occurrence
        // is the one contracted.
        let column = first_occurrence(&self.store, before, redex, &mut self.counts).unwrap_or(0);
        self.columns[step] = Some(column);
        column
    }

    /// The paints of state `state` for `marks`, each mark labelled by its
    /// number, the term of a [`MarkRule::Term`] given beside it.
    pub fn paints(&mut self, state: u64, marks: &[(MarkRule, Option<TermId>)]) -> Vec<Paint> {
        let index = usize::try_from(state).unwrap_or(usize::MAX).min(self.states.len() - 1);
        let mut paints = Vec::new();
        for (number, (rule, term)) in marks.iter().enumerate() {
            let label = Label::mark(number);
            match rule {
                MarkRule::Redex => {
                    if index < self.steps.len() {
                        let root = self.steps[index].redex;
                        let column = self.column(index);
                        paints.push(Paint {
                            root,
                            occurrences: Occurrences::At(column),
                            label,
                            labelling: Labelling::Departure,
                        });
                    }
                }
                MarkRule::Argument => {
                    if index < self.steps.len() {
                        let column = self.column(index);
                        if let Node::App(function, argument) =
                            self.store.node(self.steps[index].redex)
                        {
                            let width = occurrences_count(&self.store, function, &mut self.counts);
                            paints.push(Paint {
                                root: argument,
                                occurrences: Occurrences::At(column + 4 * width),
                                label,
                                labelling: Labelling::Departure,
                            });
                        }
                    }
                    if index > 0 {
                        let before = index - 1;
                        let column = self.column(before);
                        let step = self.steps[before];
                        if let Node::App(_, argument) = self.store.node(step.redex) {
                            let width =
                                occurrences_count(&self.store, step.contractum, &mut self.counts);
                            let last = column + (4 * width).saturating_sub(2);
                            paints.push(Paint {
                                root: argument,
                                occurrences: Occurrences::Within(column, last),
                                label,
                                labelling: Labelling::Arrival,
                            });
                        }
                    }
                }
                MarkRule::Contractum => {
                    if index > 0 {
                        let column = self.column(index - 1);
                        paints.push(Paint {
                            root: self.steps[index - 1].contractum,
                            occurrences: Occurrences::At(column),
                            label,
                            labelling: Labelling::Arrival,
                        });
                    }
                }
                // Only a run reduces applications, and only a step in
                // motion is coloured by its parts; a picture paints the
                // redex whole.
                MarkRule::Current | MarkRule::Binder | MarkRule::Link => {}
                MarkRule::Term(_) => {
                    if let Some(root) = *term {
                        paints.push(Paint {
                            root,
                            occurrences: Occurrences::Every,
                            label,
                            labelling: Labelling::Both,
                        });
                    }
                }
            }
        }
        paints
    }
}

#[cfg(test)]
mod tests {
    use lambda_syntax::named::NoDefinitions;

    use super::*;

    fn stepped(text: &str) -> SteppedTerm {
        SteppedTerm::new(
            text,
            TermStore::new(),
            &NoDefinitions,
            Strategy::NormalOrder,
            StepLimit::DEFAULT,
        )
        .unwrap()
    }

    #[test]
    fn states_are_kept_and_the_normal_form_holds() {
        let mut term = stepped("(λx. x x) ((λy. y) (λz. z))");
        assert_eq!(term.total().unwrap(), 4);
        let last = term.state(4);
        assert_eq!(term.state(99), last);
        assert!(matches!(term.store().node(last), Node::Abs(_)));
    }

    #[test]
    fn a_reduction_past_its_limit_is_an_error() {
        let mut term = SteppedTerm::new(
            "(λx. x x) (λx. x x)",
            TermStore::new(),
            &NoDefinitions,
            Strategy::NormalOrder,
            StepLimit::steps(5),
        )
        .unwrap();
        assert_eq!(term.total(), Err(SourceError::TooManySteps { limit: StepLimit::steps(5) }));
    }

    #[test]
    fn text_that_is_no_term_is_an_error_with_its_place() {
        let error = SteppedTerm::new(
            "λx. (x",
            TermStore::new(),
            &NoDefinitions,
            Strategy::NormalOrder,
            StepLimit::DEFAULT,
        )
        .unwrap_err();
        assert!(matches!(error, SourceError::Syntax { .. }));
    }

    #[test]
    fn the_redex_and_its_argument_are_painted_where_they_stand() {
        let mut term = stepped("λa. a ((λx. x x) (λy. y))");
        term.reach(2).unwrap();
        let marks =
            [(MarkRule::Redex, None), (MarkRule::Argument, None), (MarkRule::Contractum, None)];
        let paints = term.paints(0, &marks);
        // The redex starts after the stem of a: one occurrence, four columns.
        assert_eq!(paints[0].occurrences, Occurrences::At(4));
        assert_eq!(paints[0].labelling, Labelling::Departure);
        // Its argument after λx. x x: two occurrences more.
        assert_eq!(paints[1].occurrences, Occurrences::At(12));
        let after = term.paints(1, &marks);
        let arrival: Vec<_> =
            after.iter().filter(|paint| paint.labelling == Labelling::Arrival).collect();
        assert_eq!(arrival.len(), 2);
        assert!(arrival.iter().any(|paint| paint.occurrences == Occurrences::At(4)));
        assert!(arrival.iter().any(|paint| paint.occurrences == Occurrences::Within(4, 10)));
    }
}
