# Strong reduction tests

1,197 pairs of a lambda term and its beta-normal form, both in binary lambda
calculus, from Marvin Borner's
[strong-reduction-tests](https://github.com/marvinborner/strong-reduction-tests)
at commit `4ee66cb5ac8df8c8d45b6ddfff16799d60879627`. The suite is rebuilt from
the hand-written tests of the [bruijn](https://bruijn.marvinborner.de) language
and covers many data structures and numeral systems. It is distributed under
the MIT licence; see `LICENSE`.

`cases.txt.gz` holds one case per line:

```text
<term in BLC> <normal form in BLC>
```

It was produced from the upstream `tests` file by dropping the colourised
bruijn source at the start of each line, which upstream keeps only for
display, and compressing the rest.
