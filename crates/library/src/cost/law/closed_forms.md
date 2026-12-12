Measured on the machine with closed subterms shared, and garbage collected from 1048576 objects on, then whenever the heap has grown 3-fold. A dash where the counts are no polynomial of degree 6 or less.

| law | input | sizes | beta-steps | instructions | thunks |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `binary_add x x` | ones(k) | 2 to 24 | 16k + 18 | 38k + 51 | 4k + 9 |
| `binary_add x x` | power(k) | 2 to 24 | 16k + 18 | 38k + 51 | 4k + 9 |
| `binary_add x x` | alternating(k) | 2 to 24 | 16k + 18 | 38k + 51 | 4k + 9 |
| `binary_add x x` | random(k, seed 1) | 2 to 24 | 16k + 18 | 38k + 51 | 4k + 9 |
| `binary_compare x x` | ones(k) | 2 to 24 | 13k + 12 | 27k + 33 | 2k + 6 |
| `binary_compare x x` | power(k) | 2 to 24 | 13k + 12 | 27k + 33 | 2k + 6 |
| `binary_compare x x` | alternating(k) | 2 to 24 | 13k + 12 | 27k + 33 | 2k + 6 |
| `binary_compare x x` | random(k, seed 1) | 2 to 24 | 13k + 12 | 27k + 33 | 2k + 6 |
| `binary_multiply x x` | ones(k) | 2 to 24 | 14k² + 20k + 7 | 29k² + 54k + 23 | 3k² + 4k + 10 |
| `binary_multiply x x` | power(k) | 2 to 24 | 14k + 21 | 38k + 49 | 2k + 11 |
