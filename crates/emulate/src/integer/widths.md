# The widths measured

Each configuration was measured against the float pass of the same
model's files, by the `llama` example's `widths` command: on 33 texts
(licences, copyright notices, docstrings, repository documents,
paragraphs, documentation comments, and the prompts and steps of a
reference's cases), the share of positions at which the integer pass
chooses the token the float pass chooses; the reference's 96 steps it
chooses as the float pass does; and how many of the 96 greedy tokens it
writes from the cases' prompts are the reference's before the first that
is not. The bar for a model's own choice is all 96 steps and all 96
greedy tokens. A configuration is named as the example names it: `wWaA`
is [`QuantiseOptions::STORIES_260K`] with
[`with_widths(W, A)`](QuantiseOptions::with_widths), and `e6p14` sets
the `exponent` to 6 and the `power` to 14.

| configuration | constant | SmolLM2-135M: same choice % / steps / greedy | SmolLM2-360M: same choice % / steps / greedy | beta-steps a token at 135M's size |
|---|---|---|---|---|
| w16a16+e6p14 | | 99.88 / 96 / 96 | 99.91 / 96 / 96 | |
| w14a12+e6p14 | `DEFAULT`, `SMOLLM2_360M` | 99.83 / 96 / 96 | 99.86 / 96 / 96 | 1.050e11 for w14a12 |
| w12a12+e6p14 | | 99.57 / 96 / 96 | 99.68 / 95 / 90 | 9.216e10 for w12a12 |
| w12a10+e6p14 | `SMOLLM2_135M` | 99.18 / 96 / 96 | 99.10 / 92 / 70 | 7.999e10 |
| w11a10+e6p14 | | 98.87 / 95 / 81 | 99.16 / 93 / 74 | |
| w10a10+e6p14 | | 98.23 / 94 / 78 | 98.90 / 95 / 80 | |
| w12a8+e6p14 | | 97.42 / 95 / 85 | 96.96 / 91 / 52 | |
| stories260K's | `STORIES_260K` | 96.07 / 93 / 69 | 96.12 / 92 / 62 | 5.178e10 |

The shares of SmolLM2-135M for `DEFAULT`, `SMOLLM2_135M` and
`STORIES_260K` are over its 6,037 positions, the others over 3,669 of
them; SmolLM2-360M's are over 3,669. The beta-steps a token are the
`project` command's, made at commit 14ba0c5 from 16 positions of a
licence, the last 4 measured: every product of a row and every other
kind of application sampled, reduced, and scaled to a whole token. A row
that names a configuration without `e6p14` was projected without it,
which moved SmolLM2-135M's `w12a10` by a fraction of a percent.
