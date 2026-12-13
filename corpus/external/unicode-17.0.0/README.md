# Unicode Character Database 17.0.0

One file of the [Unicode Character Database](https://www.unicode.org/ucd/),
version 17.0.0, unchanged. It is distributed under the Unicode License V3;
see `LICENSE`, fetched from <https://www.unicode.org/license.txt>.

| file                         | source                                                                    | sha256                                                             |
|------------------------------|---------------------------------------------------------------------------|--------------------------------------------------------------------|
| `DerivedGeneralCategory.txt` | <https://www.unicode.org/Public/17.0.0/ucd/extracted/DerivedGeneralCategory.txt> | `d62e5bab70ca74f099343f71224fa051cb1fdd61a1ab45c0488c44cfc0b6102e` |
| `LICENSE`                    | <https://www.unicode.org/license.txt>                                     | `e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96` |

They were fetched on 2026-12-13.

## Why this version

The tokenizers of Hugging Face's `tokenizers` library that split off digits
one at a time (the pre-tokenizer `Digits`) test a character with Rust's
`char::is_numeric`, which accepts the general categories `Nd`, `Nl` and `No`
of the Unicode version of the compiler that built the library. Release
0.23.3 of its Python package was uploaded in October 2026, built by a stable
compiler that the package does not pin; Rust 1.95, for one, follows 17.0.0.

This was confirmed by running the released package on every code point but
the surrogates: it splits off as digits exactly the numbers of this file,
which are those of 16.0.0 and thirteen more (`U+11DE0..U+11DE9` and
`U+16FF4..U+16FF6`).

The regular expression of the same tokenizers follows 16.0.0; see
`../unicode-16.0.0`.

`lambda_corpus::external::unicode` reads the file.
