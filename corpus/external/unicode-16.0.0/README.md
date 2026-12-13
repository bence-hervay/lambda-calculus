# Unicode Character Database 16.0.0

Two files of the [Unicode Character Database](https://www.unicode.org/ucd/),
version 16.0.0, unchanged. They are distributed under the Unicode License V3;
see `LICENSE`, fetched from <https://www.unicode.org/license.txt>.

| file                         | source                                                                    | sha256                                                             |
|------------------------------|---------------------------------------------------------------------------|--------------------------------------------------------------------|
| `DerivedGeneralCategory.txt` | <https://www.unicode.org/Public/16.0.0/ucd/extracted/DerivedGeneralCategory.txt> | `7676ab755a41ef82108460238569e60ad65c191ddafe61b36c6765ec1353f293` |
| `PropList.txt`               | <https://www.unicode.org/Public/16.0.0/ucd/PropList.txt>                  | `53d614508e2a0b2305a8aa21cd60d993de9326cdf65993660dfcce4503548583` |
| `LICENSE`                    | <https://www.unicode.org/license.txt>                                     | `e7a93b009565cfce55919a381437ac4db883e9da2126fa28b91d12732bc53d96` |

They were fetched on 2026-12-13.

## Why this version

The tokenizers of Hugging Face's `tokenizers` library cut text with a regular
expression (`\p{L}`, `\p{N}`, `\s`) before they merge bytes. The library
matches it with Oniguruma: release 0.23.3 of its Python package locks the
crate `onig` 6.5.3, which builds `onig_sys` 69.9.3, which bundles Oniguruma
6.9.10, whose tables declare `UNICODE_PROPERTY_VERSION 160000`. A
tokenizer is reproduced exactly only with the classes of that version, so
this is the version of the regular expression's letters (general categories
`L*`), numbers (`N*`) and white space (the property `White_Space`).

This was confirmed by running the released package on every code point but
the surrogates: its regular expression treats as letters, numbers and white
space exactly the code points these files give, and none other.

The same tokenizers split off digits one at a time by another test, Rust's
`char::is_numeric`, which follows the Unicode version of the compiler that
built the package; `../unicode-17.0.0` holds the categories for that.

`lambda_corpus::external::unicode` reads both files.
