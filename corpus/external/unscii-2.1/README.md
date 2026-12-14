# unscii 2.1: unscii-8

The 8 × 8 font of [unscii](http://viznut.fi/unscii/) by viznut, version 2.1,
unchanged, in the `.hex` format of GNU Unifont: a glyph a line,
`CODEPOINT:BITMAP`, each of the eight rows two hexadecimal digits. It is in
the Public Domain; `LICENSE` is the statement that says so, the first lines
of `unscii.txt` in the source archive
<http://viznut.fi/unscii/unscii-2.1-src.tar.gz>
(sha256 `4d1215d495e49d005ae70828ec1529e997049b9a7f152b9439d78c7e70c65b57`).
Only `unscii-16-full`, which this directory does not hold, takes glyphs from
Unifont and falls under the GPL.

| file          | source                                    | sha256                                                             |
|---------------|-------------------------------------------|--------------------------------------------------------------------|
| `unscii-8.hex`| <http://viznut.fi/unscii/unscii-8.hex>    | `03094f7fbab7085cf6a6b624cee61e47e71ce5d0c2f308c2f4436afdc17f776c` |
| `LICENSE`     | lines 1–15 of `unscii.txt` in the archive | `a1475c586efa47dddb6e9a4af16f6b8951aef8d0dedada6fed12a959f3a82d16` |

They were fetched on 2026-12-14.

The file has 3,191 glyphs, 8 pixels high; all are 8 wide but that of
`U+0000`, which is 16. Its printable ASCII glyphs light rows 0 to 6 of the
eight, and only `, ; _ g j p q y` reach down to row 7.

`lambda_corpus::external::fonts` holds the file, and the display family of
`lambda-library` draws text in it by default.
