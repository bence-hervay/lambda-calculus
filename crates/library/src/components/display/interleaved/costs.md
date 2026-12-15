| appended    | to a page       | ribbon β | interleaved β |
| :---------- | :-------------- | -------: | ------------: |
| nothing     | empty           |       53 |         69216 |
| `a`         | empty           |     1161 |         75597 |
| `.`         | empty           |      381 |         71561 |
| ` the`      | empty           |     5085 |         88319 |
| a line feed | empty           |       99 |         69262 |
| a line feed | on its last row |      480 |        454373 |
| `a`         | full            |     1569 |        525568 |

| part of an append                                              | ribbon β | interleaved β |
| :------------------------------------------------------------- | -------: | ------------: |
| the render (nothing appended)                                  |       53 |         69216 |
| a glyph (`a` beyond nothing)                                   |     1108 |          6381 |
| a lit pixel of `a`                                             |       55 |           319 |
| a scroll (a line feed on the last row beyond one on the first) |      381 |        385111 |

`a` lights 20 pixels; a pixel is a glyph's share of its cost.
