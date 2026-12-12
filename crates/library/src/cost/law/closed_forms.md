A dash where the counts are no polynomial of degree 6 or less.

On the machine with closed subterms shared, and garbage collected from 1048576 objects on, then whenever the heap has grown 3-fold:

| law | input | sizes | beta-steps | instructions | thunks | peak-survivors |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| `church_less_or_equal k k` | ones(k) | 1 to 48 | 4k + 7 | 10k + 18 | 2k + 1 | 0 |
| `church_equal k k` | ones(k) | 1 to 48 | 8k + 20 | 20k + 45 | 4k + 2 | 0 |
| `church_compare k k` | ones(k) | 1 to 48 | 8k + 20 | 20k + 45 | 4k + 1 | 0 |
| `church_subtract k k` | ones(k) | 1 to 48 | 5k + 13 | 12k + 32 | 2k + 4 | 0 |
| `unary_add k k` | ones(k) | 1 to 24 | 8k + 7 | 24k + 20 | 2k + 4 | 0 |
| `unary_multiply k k` | ones(k) | 1 to 24 | 6k² + 13k + 10 | 16k² + 29k + 27 | k² + 3k + 6 | 0 |
| `unary_subtract k k` | ones(k) | 1 to 24 | 10k + 7 | 21k + 20 | k + 4 | 0 |
| `unary_less_or_equal k k` | ones(k) | 1 to 24 | 10k + 7 | 21k + 20 | k + 4 | 0 |
| `unary_equal k k` | ones(k) | 1 to 24 | 10k + 10 | 21k + 27 | 2k + 5 | 0 |
| `unary_compare k k` | ones(k) | 1 to 24 | 10k + 9 | 21k + 26 | 2k + 5 | 0 |
| `binary_add x x` | ones(k) | 2 to 24 | 16k + 18 | 38k + 51 | 4k + 9 | 0 |
| `binary_add x x` | power(k) | 2 to 24 | 16k + 18 | 38k + 51 | 4k + 9 | 0 |
| `binary_add x x` | alternating(k) | 2 to 24 | 16k + 18 | 38k + 51 | 4k + 9 | 0 |
| `binary_add x x` | random(k, seed 1) | 2 to 24 | 16k + 18 | 38k + 51 | 4k + 9 | 0 |
| `binary_compare x x` | ones(k) | 2 to 24 | 13k + 12 | 27k + 33 | 2k + 6 | 0 |
| `binary_compare x x` | power(k) | 2 to 24 | 13k + 12 | 27k + 33 | 2k + 6 | 0 |
| `binary_compare x x` | alternating(k) | 2 to 24 | 13k + 12 | 27k + 33 | 2k + 6 | 0 |
| `binary_compare x x` | random(k, seed 1) | 2 to 24 | 13k + 12 | 27k + 33 | 2k + 6 | 0 |
| `binary_equal x x` | ones(k) | 2 to 24 | 12k + 11 | 25k + 29 | 2k + 5 | 0 |
| `binary_equal x x` | power(k) | 2 to 24 | 12k + 11 | 25k + 29 | 2k + 5 | 0 |
| `binary_equal x x` | alternating(k) | 2 to 24 | 12k + 11 | 25k + 29 | 2k + 5 | 0 |
| `binary_equal x x` | random(k, seed 1) | 2 to 24 | 12k + 11 | 25k + 29 | 2k + 5 | 0 |
| `binary_equal x (x + 1)` | ones(k) | 2 to 24 | 13 | 32 | 5 | 0 |
| `binary_equal x (x + 1)` | power(k) | 2 to 24 | 13 | 32 | 5 | 0 |
| `binary_equal x (x + 1)` | alternating(k) | 2 to 24 | 13 | 32 | 5 | 0 |
| `binary_equal x (x + 1)` | random(k, seed 1) | 2 to 24 | 13 | 32 | 5 | 0 |
| `binary_multiply x x` | ones(k) | 2 to 24 | 14k² + 20k + 7 | 29k² + 54k + 23 | 3k² + 4k + 10 | 0 |
| `binary_multiply x x` | power(k) | 2 to 24 | 14k + 21 | 38k + 49 | 2k + 11 | 0 |
| `binary_subtract x x` | ones(k) | 2 to 24 | 22k + 19 | 47k + 49 | 6k + 8 | 0 |
| `binary_subtract x x` | power(k) | 2 to 24 | 22k + 19 | 47k + 49 | 6k + 8 | 0 |
| `binary_subtract x x` | alternating(k) | 2 to 24 | 22k + 19 | 47k + 49 | 6k + 8 | 0 |
| `binary_subtract x x` | random(k, seed 1) | 2 to 24 | 22k + 19 | 47k + 49 | 6k + 8 | 0 |
| `binary_subtract x ones(k)` | power(k) | 2 to 24 | 17k + 18 | 36k + 46 | 5k + 8 | 0 |
| `binary_subtract x ones(k)` | alternating(k) | 2 to 24 | 17k + 18 | 36k + 46 | 5k + 8 | 0 |
| `binary_subtract x 1` | power(k) | 3 to 24 | 8k + 34 | 22k + 75 | 2k + 14 | 0 |
| `binary_subtract x 1` | ones(k) | 2 to 24 | 44 | 4k + 101 | 15 | 0 |
| `binary_divide x(2k) x(k)` | ones(k) | 2 to 16 | (15k² + 175k + 118) / 2 | (31k² + 381k + 296) / 2 | 2k² + 18k + 23 | 0 |
| `binary_divide x(2k) x(k)` | power(k) | 2 to 16 | 78k + 67 | 170k + 163 | 15k + 22 | 0 |
| `binary_quotient x 1` | ones(k) | 2 to 24 | 57k + 42 | 126k + 100 | 13k + 18 | 0 |
| `binary_quotient x 1` | power(k) | 2 to 24 | 43k + 60 | 95k + 140 | 7k + 24 | 0 |
| `binary_power 1 x` | ones(k) | 2 to 24 | 61k + 17 | 131k + 49 | 13k + 10 | 0 |
| `binary_power 1 x` | power(k) | 2 to 24 | 35k + 43 | 75k + 105 | 7k + 16 | 0 |
| `binary_minimum x x` | ones(k) | 2 to 24 | 13k + 22 | 31k + 54 | 2k + 7 | 0 |
| `binary_minimum x x` | power(k) | 2 to 24 | 13k + 22 | 31k + 54 | 2k + 7 | 0 |
| `binary_minimum x x` | alternating(k) | 2 to 24 | 13k + 22 | 31k + 54 | 2k + 7 | 0 |
| `binary_minimum x x` | random(k, seed 1) | 2 to 24 | 13k + 22 | 31k + 54 | 2k + 7 | 0 |
| `binary_maximum x x` | ones(k) | 2 to 24 | 13k + 22 | 31k + 54 | 2k + 7 | 0 |
| `binary_maximum x x` | power(k) | 2 to 24 | 13k + 22 | 31k + 54 | 2k + 7 | 0 |
| `binary_maximum x x` | alternating(k) | 2 to 24 | 13k + 22 | 31k + 54 | 2k + 7 | 0 |
| `binary_maximum x x` | random(k, seed 1) | 2 to 24 | 13k + 22 | 31k + 54 | 2k + 7 | 0 |
| `binary_shift_left x k` | ones(k) | 2 to 24 | k + 8 | 11k + 21 | k + 1 | 0 |
| `binary_shift_left x k` | power(k) | 2 to 24 | k + 8 | 11k + 21 | k + 1 | 0 |
| `binary_shift_left x k` | alternating(k) | 2 to 24 | k + 8 | 11k + 21 | k + 1 | 0 |
| `binary_shift_left x k` | random(k, seed 1) | 2 to 24 | k + 8 | 11k + 21 | k + 1 | 0 |
| `binary_shift_right x k` | ones(k) | 2 to 24 | 5k + 4 | 11k + 13 | k + 1 | 0 |
| `binary_shift_right x k` | power(k) | 2 to 24 | 5k + 4 | 11k + 13 | k + 1 | 0 |
| `binary_shift_right x k` | alternating(k) | 2 to 24 | 5k + 4 | 11k + 13 | k + 1 | 0 |
| `binary_shift_right x k` | random(k, seed 1) | 2 to 24 | 5k + 4 | 11k + 13 | k + 1 | 0 |
| `binary_low_bits x k` | ones(k) | 2 to 24 | 7k + 5 | 20k + 15 | 2k + 1 | 0 |
| `binary_low_bits x k` | power(k) | 2 to 24 | 12k | 30k + 5 | 2k + 1 | 0 |
| `binary_and x x` | ones(k) | 2 to 24 | 13k + 8 | 32k + 23 | 2k + 4 | 0 |
| `binary_and x x` | power(k) | 2 to 24 | 18k + 3 | 42k + 13 | 2k + 4 | 0 |
| `binary_or x x` | ones(k) | 2 to 24 | 13k + 8 | 32k + 23 | 2k + 4 | 0 |
| `binary_or x x` | power(k) | 2 to 24 | 13k + 8 | 32k + 23 | 2k + 4 | 0 |
| `binary_or x x` | alternating(k) | 2 to 24 | 13k + 8 | 32k + 23 | 2k + 4 | 0 |
| `binary_or x x` | random(k, seed 1) | 2 to 24 | 13k + 8 | 32k + 23 | 2k + 4 | 0 |
| `binary_xor x x` | ones(k) | 2 to 24 | 16k + 8 | 34k + 23 | 2k + 4 | 0 |
| `binary_xor x x` | power(k) | 2 to 24 | 16k + 8 | 34k + 23 | 2k + 4 | 0 |
| `binary_xor x x` | alternating(k) | 2 to 24 | 16k + 8 | 34k + 23 | 2k + 4 | 0 |
| `binary_xor x x` | random(k, seed 1) | 2 to 24 | 16k + 8 | 34k + 23 | 2k + 4 | 0 |
| `reverse x` | ones(k) | 2 to 24 | 10k + 7 | 26k + 20 | 2k + 4 | 0 |
| `reverse x` | alternating(k) | 2 to 24 | 10k + 7 | 26k + 22 | 2k + 4 | 0 |
| `reverse x` | random(k, seed 1) | 2 to 24 | 10k + 7 | - | 2k + 4 | 0 |
| `fold_left first false x` | ones(k) | 2 to 24 | 11k + 8 | 24k + 23 | 2k + 5 | 0 |
| `fold_left first false x` | alternating(k) | 2 to 24 | 11k + 8 | 24k + 23 | 2k + 5 | 0 |
| `fold_left first false x` | random(k, seed 1) | 2 to 24 | 11k + 8 | 24k + 23 | 2k + 5 | 0 |
| `index x (k - 1)` | ones(k) | 2 to 24 | 5k + 5 | 11k + 17 | k + 1 | 0 |
| `index x (k - 1)` | alternating(k) | 2 to 24 | 5k + 5 | 11k + 17 | k + 1 | 0 |
| `index x (k - 1)` | random(k, seed 1) | 2 to 24 | 5k + 5 | 11k + 17 | k + 1 | 0 |
| `vector_dot_with same same true x x` | ones(k) | 2 to 24 | 24k + 10 | 53k + 28 | 7k + 6 | 0 |
| `vector_dot_with same same true x x` | alternating(k) | 2 to 24 | 24k + 10 | 53k + 28 | 7k + 6 | 0 |
| `vector_dot_with same same true x x` | random(k, seed 1) | 2 to 24 | 24k + 10 | 53k + 28 | 7k + 6 | 0 |
| `vector_argmax_with before x` | ones(k) | 2 to 24 | 16k + 1 | 34k + 7 | 4k | 0 |
| `binary_vector_dot x x (2 entries)` | ones(k) | 2 to 16 | 28k² + 66k + 58 | 58k² + 153k + 139 | 6k² + 13k + 25 | 0 |
| `binary_vector_argmax x (4 entries)` | ones(k) | 2 to 16 | 35k + 99 | 71k + 219 | 4k + 25 | 0 |
| `binary_vector_argmax x (4 entries)` | alternating(k) | 2 to 16 | 35k + 99 | - | 4k + 25 | 0 |
| `binary_vector_argmax x (4 entries)` | random(k, seed 1) | 2 to 16 | 35k + 99 | - | 4k + 25 | 0 |
| `integer_vector_dot x x (2 entries)` | ones(k) | 2 to 16 | 28k² + 66k + 89 | 58k² + 153k + 207 | 6k² + 13k + 25 | 0 |
| `integer_vector_argmax x (4 entries)` | ones(k) | 2 to 16 | 13k + 113 | 27k + 245 | 2k + 26 | 0 |
| `integer_vector_argmax x (4 entries)` | alternating(k) | 2 to 16 | 13k + 113 | 27k + 245 | 2k + 26 | 0 |
| `integer_vector_argmax x (4 entries)` | random(k, seed 1) | 2 to 16 | 13k + 113 | 27k + 245 | 2k + 26 | 0 |
| `fixed_vector_dot k x x (2 entries)` | ones(k) | 3 to 16 | 28k² + 71k + 128 | 58k² + 160k + 290 | 6k² + 14k + 30 | 0 |
| `fixed_vector_positive_part x` | ones(k) | 2 to 24 | 15k + 7 | 41k + 27 | 3k + 4 | 0 |
| `fixed_vector_positive_part x` | alternating(k) | 2 to 24 | 15k + 7 | - | 3k + 4 | 0 |
| `fixed_vector_positive_part x` | random(k, seed 1) | 2 to 24 | 15k + 7 | - | 3k + 4 | 0 |
| `fixed_vector_add x x (2 entries)` | ones(k) | 2 to 24 | 30k + 89 | 71k + 227 | 7k + 22 | 0 |
| `fixed_vector_add x x (2 entries)` | alternating(k) | 2 to 24 | 30k + 89 | 71k + 227 | 7k + 22 | 0 |
| `fixed_vector_add x x (2 entries)` | random(k, seed 1) | 2 to 24 | 30k + 89 | 71k + 227 | 7k + 22 | 0 |
| `matrix_transpose x` | ones(k) | 2 to 12 | 14k² + 12k + 7 | 34k² + 31k + 23 | 2k² + 5k + 5 | 0 |
| `matrix_transpose x` | alternating(k) | 2 to 12 | 14k² + 12k + 7 | 34k² + 31k + 25 | 2k² + 5k + 5 | 0 |
| `matrix_transpose x` | random(k, seed 1) | 2 to 12 | 14k² + 12k + 7 | 34k² + 31k + 25 | 2k² + 5k + 5 | 0 |
| `matrix_map not x` | ones(k) | 2 to 12 | 11k² + 13k + 10 | 30k² + 35k + 27 | 2k² + 3k + 5 | 0 |
| `matrix_map not x` | alternating(k) | 2 to 12 | 11k² + 13k + 10 | 30k² + 35k + 27 | 2k² + 3k + 5 | 0 |
| `matrix_map not x` | random(k, seed 1) | 2 to 12 | 11k² + 13k + 10 | 30k² + 35k + 27 | 2k² + 3k + 5 | 0 |
| `matrix_zip_with same x x` | ones(k) | 2 to 12 | 19k² + 19k + 12 | 47k² + 47k + 32 | 4k² + 3k + 6 | 0 |
| `matrix_zip_with same x x` | alternating(k) | 2 to 12 | 19k² + 19k + 12 | 47k² + 47k + 32 | 4k² + 3k + 6 | 0 |
| `matrix_zip_with same x x` | random(k, seed 1) | 2 to 12 | 19k² + 19k + 12 | 47k² + 47k + 32 | 4k² + 3k + 6 | 0 |
| `matrix_apply_with same same true x v` | ones(k) | 2 to 12 | 22k² + 17k + 19 | 48k² + 44k + 48 | 6k² + 4k + 9 | 0 |
| `matrix_apply_with same same true x v` | alternating(k) | 2 to 12 | 22k² + 17k + 19 | 48k² + 44k + 48 | 6k² + 4k + 9 | 0 |
| `matrix_apply_with same same true x v` | random(k, seed 1) | 2 to 12 | 22k² + 17k + 19 | 48k² + 44k + 48 | 6k² + 4k + 9 | 0 |
| `matrix_multiply_with same same true x x` | ones(k) | 2 to 9 | 22k³ + 25k² + 28k + 26 | 48k³ + 60k² + 69k + 66 | 6k³ + 4k² + 9k + 13 | 0 |
| `matrix_multiply_with same same true x x` | alternating(k) | 2 to 9 | 22k³ + 25k² + 28k + 26 | 48k³ + 60k² + 69k + 66 | 6k³ + 4k² + 9k + 13 | 0 |
| `matrix_multiply_with same same true x x` | random(k, seed 1) | 2 to 9 | 22k³ + 25k² + 28k + 26 | 48k³ + 60k² + 69k + 66 | 6k³ + 4k² + 9k + 13 | 0 |
| `binary_matrix_apply x v (2 × 2)` | ones(k) | 2 to 16 | 56k² + 126k + 129 | 116k² + 291k + 306 | 12k² + 23k + 43 | 0 |
| `binary_matrix_multiply x x (2 × 2)` | ones(k) | 2 to 16 | 112k² + 246k + 322 | 232k² + 567k + 752 | 24k² + 43k + 91 | 0 |
| `integer_matrix_apply x v (2 × 2)` | ones(k) | 2 to 16 | 56k² + 126k + 191 | 116k² + 291k + 442 | 12k² + 23k + 43 | 0 |
| `integer_matrix_multiply x x (2 × 2)` | ones(k) | 2 to 16 | 112k² + 246k + 446 | 232k² + 567k + 1024 | 24k² + 43k + 91 | 0 |
| `fixed_matrix_apply k x v (2 × 2)` | ones(k) | 3 to 16 | 56k² + 136k + 285 | 116k² + 305k + 643 | 12k² + 25k + 56 | 0 |
| `fixed_matrix_multiply k x x (2 × 2)` | ones(k) | 3 to 16 | 112k² + 266k + 651 | 232k² + 595k + 1462 | 24k² + 47k + 119 | 0 |
| `trie_get x (trie_constant true)` | ones(k) | 1 to 24 | 6k + 10 | 13k + 26 | k + 4 | 0 |
| `trie_get x (trie_constant true)` | power(k) | 1 to 24 | 6k + 10 | 13k + 26 | k + 4 | 0 |
| `trie_get x (trie_constant true)` | alternating(k) | 1 to 24 | 6k + 10 | 13k + 26 | k + 4 | 0 |
| `trie_get x (trie_constant true)` | random(k, seed 1) | 1 to 24 | 6k + 10 | 13k + 26 | k + 4 | 0 |
| `trie_get x (trie_set x false (trie_constant true))` | ones(k) | 1 to 24 | 22k + 26 | 47k + 63 | 4k + 10 | 0 |
| `trie_get x (trie_set x false (trie_constant true))` | power(k) | 1 to 24 | 22k + 26 | 47k + 63 | 4k + 10 | 0 |
| `trie_get x (trie_set x false (trie_constant true))` | alternating(k) | 1 to 24 | 22k + 26 | 47k + 63 | 4k + 10 | 0 |
| `trie_get x (trie_set x false (trie_constant true))` | random(k, seed 1) | 1 to 24 | 22k + 26 | 47k + 63 | 4k + 10 | 0 |
| `trie_get x (trie_set_strict x false (trie_constant true))` | ones(k) | 1 to 24 | 23k + 30 | 49k + 71 | 4k + 10 | 0 |
| `trie_get x (trie_set_strict x false (trie_constant true))` | power(k) | 1 to 24 | 23k + 30 | 49k + 71 | 4k + 10 | 0 |
| `trie_get x (trie_set_strict x false (trie_constant true))` | alternating(k) | 1 to 24 | 23k + 30 | 49k + 71 | 4k + 10 | 0 |
| `trie_get x (trie_set_strict x false (trie_constant true))` | random(k, seed 1) | 1 to 24 | 23k + 30 | 49k + 71 | 4k + 10 | 0 |
| `trie_get x (trie_modify x not (trie_constant true))` | ones(k) | 1 to 24 | 22k + 29 | 47k + 70 | 4k + 11 | 0 |
| `trie_get x (trie_modify x not (trie_constant true))` | power(k) | 1 to 24 | 22k + 29 | 47k + 70 | 4k + 11 | 0 |
| `trie_get x (trie_modify x not (trie_constant true))` | alternating(k) | 1 to 24 | 22k + 29 | 47k + 70 | 4k + 11 | 0 |
| `trie_get x (trie_modify x not (trie_constant true))` | random(k, seed 1) | 1 to 24 | 22k + 29 | 47k + 70 | 4k + 11 | 0 |
| `integer_add x x` | ones(k) | 2 to 24 | 16k + 29 | 38k + 78 | 4k + 10 | 0 |
| `integer_add x x` | power(k) | 2 to 24 | 16k + 29 | 38k + 78 | 4k + 10 | 0 |
| `integer_add x x` | alternating(k) | 2 to 24 | 16k + 29 | 38k + 78 | 4k + 10 | 0 |
| `integer_add x x` | random(k, seed 1) | 2 to 24 | 16k + 29 | 38k + 78 | 4k + 10 | 0 |
| `integer_add -x -x` | ones(k) | 2 to 24 | 16k + 29 | 38k + 78 | 4k + 10 | 0 |
| `integer_add -x -x` | power(k) | 2 to 24 | 16k + 29 | 38k + 78 | 4k + 10 | 0 |
| `integer_add -x -x` | alternating(k) | 2 to 24 | 16k + 29 | 38k + 78 | 4k + 10 | 0 |
| `integer_add -x -x` | random(k, seed 1) | 2 to 24 | 16k + 29 | 38k + 78 | 4k + 10 | 0 |
| `integer_add x -x` | ones(k) | 2 to 24 | 23k + 33 | 49k + 77 | 7k + 10 | 0 |
| `integer_add x -x` | power(k) | 2 to 24 | 23k + 33 | 49k + 77 | 7k + 10 | 0 |
| `integer_add x -x` | alternating(k) | 2 to 24 | 23k + 33 | 49k + 77 | 7k + 10 | 0 |
| `integer_add x -x` | random(k, seed 1) | 2 to 24 | 23k + 33 | 49k + 77 | 7k + 10 | 0 |
| `integer_subtract x x` | ones(k) | 2 to 24 | 23k + 40 | 49k + 92 | 7k + 11 | 0 |
| `integer_subtract x x` | power(k) | 2 to 24 | 23k + 40 | 49k + 92 | 7k + 11 | 0 |
| `integer_subtract x x` | alternating(k) | 2 to 24 | 23k + 40 | 49k + 92 | 7k + 11 | 0 |
| `integer_subtract x x` | random(k, seed 1) | 2 to 24 | 23k + 40 | 49k + 92 | 7k + 11 | 0 |
| `integer_difference x x` | ones(k) | 2 to 24 | 23k + 23 | 49k + 57 | 7k + 10 | 0 |
| `integer_difference x x` | power(k) | 2 to 24 | 23k + 23 | 49k + 57 | 7k + 10 | 0 |
| `integer_difference x x` | alternating(k) | 2 to 24 | 23k + 23 | 49k + 57 | 7k + 10 | 0 |
| `integer_difference x x` | random(k, seed 1) | 2 to 24 | 23k + 23 | 49k + 57 | 7k + 10 | 0 |
| `integer_multiply -x x` | ones(k) | 2 to 24 | 14k² + 20k + 18 | 29k² + 54k + 50 | 3k² + 4k + 11 | 0 |
| `integer_multiply -x x` | power(k) | 2 to 24 | 14k + 32 | 38k + 76 | 2k + 12 | 0 |
| `integer_compare -x -x` | ones(k) | 2 to 24 | 13k + 22 | 27k + 53 | 2k + 7 | 0 |
| `integer_compare -x -x` | power(k) | 2 to 24 | 13k + 22 | 27k + 53 | 2k + 7 | 0 |
| `integer_compare -x -x` | alternating(k) | 2 to 24 | 13k + 22 | 27k + 53 | 2k + 7 | 0 |
| `integer_compare -x -x` | random(k, seed 1) | 2 to 24 | 13k + 22 | 27k + 53 | 2k + 7 | 0 |
| `integer_compare x -x` | ones(k) | 2 to 24 | 10 | 26 | 3 | 0 |
| `integer_compare x -x` | power(k) | 2 to 24 | 10 | 26 | 3 | 0 |
| `integer_compare x -x` | alternating(k) | 2 to 24 | 10 | 26 | 3 | 0 |
| `integer_compare x -x` | random(k, seed 1) | 2 to 24 | 10 | 26 | 3 | 0 |
| `integer_equal -x -x` | ones(k) | 2 to 24 | 12k + 21 | 25k + 49 | 2k + 6 | 0 |
| `integer_equal -x -x` | power(k) | 2 to 24 | 12k + 21 | 25k + 49 | 2k + 6 | 0 |
| `integer_equal -x -x` | alternating(k) | 2 to 24 | 12k + 21 | 25k + 49 | 2k + 6 | 0 |
| `integer_equal -x -x` | random(k, seed 1) | 2 to 24 | 12k + 21 | 25k + 49 | 2k + 6 | 0 |
| `integer_negate x` | ones(k) | 2 to 24 | 5 | 4k + 19 | 1 | 0 |
| `integer_negate x` | power(k) | 2 to 24 | 5 | 4k + 19 | 1 | 0 |
| `integer_negate x` | alternating(k) | 2 to 24 | 5 | 4k + 19 | 1 | 0 |
| `integer_negate x` | random(k, seed 1) | 2 to 24 | 5 | 4k + 19 | 1 | 0 |
| `integer_sign -x` | ones(k) | 2 to 24 | 5 | 15 | 1 | 0 |
| `integer_sign -x` | power(k) | 2 to 24 | 5 | 15 | 1 | 0 |
| `integer_sign -x` | alternating(k) | 2 to 24 | 5 | 15 | 1 | 0 |
| `integer_sign -x` | random(k, seed 1) | 2 to 24 | 5 | 15 | 1 | 0 |
| `integer_divide_truncated -x(2k) x(k)` | ones(k) | 2 to 24 | (15k² + 175k + 168) / 2 | (31k² + 381k + 408) / 2 | 2k² + 18k + 26 | 0 |
| `integer_divide_truncated -x(2k) x(k)` | power(k) | 2 to 24 | 78k + 92 | 170k + 219 | 15k + 25 | 0 |
| `integer_divide_truncated -ones(2k) x(k)` | power(k) | 2 to 24 | 17k² + 72k + 92 | 36k² + 163k + 219 | 5k² + 16k + 25 | 0 |
| `integer_divide_floored -ones(2k) x(k)` | power(k) | 2 to 24 | 17k² + 100k + 101 | 36k² + 219k + 256 | 5k² + 23k + 33 | 0 |
| `integer_shift_left -x k` | ones(k) | 2 to 24 | k + 15 | 11k + 40 | k + 2 | 0 |
| `integer_shift_left -x k` | power(k) | 2 to 24 | k + 15 | 11k + 40 | k + 2 | 0 |
| `integer_shift_left -x k` | alternating(k) | 2 to 24 | k + 15 | 11k + 40 | k + 2 | 0 |
| `integer_shift_left -x k` | random(k, seed 1) | 2 to 24 | k + 15 | 11k + 40 | k + 2 | 0 |
| `integer_shift_right_truncated -x k` | ones(k) | 2 to 24 | 5k + 14 | 11k + 34 | k + 2 | 0 |
| `integer_shift_right_truncated -x k` | power(k) | 2 to 24 | 5k + 14 | 11k + 34 | k + 2 | 0 |
| `integer_shift_right_truncated -x k` | alternating(k) | 2 to 24 | 5k + 14 | 11k + 34 | k + 2 | 0 |
| `integer_shift_right_truncated -x k` | random(k, seed 1) | 2 to 24 | 5k + 14 | 11k + 34 | k + 2 | 0 |
| `integer_shift_right_rounded -x k` | ones(k) | 2 to 24 | 5k + 44 | 11k + 108 | k + 9 | 0 |
| `integer_shift_right_rounded -x k` | power(k) | 2 to 24 | 5k + 44 | 11k + 108 | k + 9 | 0 |
| `integer_shift_right_rounded -x k` | alternating(k) | 2 to 24 | 5k + 44 | 11k + 108 | k + 9 | 0 |
| `integer_shift_right_rounded -x k` | random(k, seed 1) | 2 to 24 | 5k + 44 | 11k + 108 | k + 9 | 0 |
| `integer_shift_right_floored -x k` | ones(k) | 2 to 24 | 5k + 31 | 11k + 80 | k + 8 | 0 |
| `integer_shift_right_floored -x k` | power(k) | 2 to 24 | 13k + 20 | 29k + 56 | 3k + 6 | 0 |
| `fixed_multiply_rounded k -x x` | ones(k) | 2 to 24 | 14k² + 25k + 55 | 29k² + 61k + 129 | 3k² + 5k + 16 | 0 |
| `fixed_multiply_rounded k -x x` | power(k) | 2 to 24 | 19k + 72 | 45k + 162 | 3k + 19 | 0 |
| `fixed_multiply_floored k -x x` | ones(k) | 2 to 24 | 14k² + 25k + 50 | 29k² + 61k + 119 | 3k² + 5k + 17 | 0 |
| `fixed_multiply_floored k -x x` | power(k) | 2 to 24 | 43k + 32 | 99k + 74 | 9k + 12 | 0 |
| `fixed_divide_rounded k -ones(k) x` | power(k) | 2 to 24 | (39k² + 113k + 318) / 2 | 41k² + 127k + 357 | 5k² + 12k + 37 | 0 |
| `fixed_divide_rounded k -ones(k) x` | ones(k) | 2 to 24 | 79k + 156 | 173k + 352 | 16k + 38 | 0 |
| `fixed_divide_floored k -ones(k) x` | power(k) | 2 to 24 | (39k² + 113k + 232) / 2 | 41k² + 127k + 263 | 5k² + 12k + 28 | 0 |
| `fixed_divide_floored k -ones(k) x` | ones(k) | 2 to 24 | 79k + 113 | 173k + 258 | 16k + 29 | 0 |
| `fixed_from_integer k -x` | ones(k) | 2 to 24 | k + 17 | 11k + 44 | k + 2 | 0 |
| `fixed_from_integer k -x` | power(k) | 2 to 24 | k + 17 | 11k + 44 | k + 2 | 0 |
| `fixed_from_integer k -x` | alternating(k) | 2 to 24 | k + 17 | 11k + 44 | k + 2 | 0 |
| `fixed_from_integer k -x` | random(k, seed 1) | 2 to 24 | k + 17 | 11k + 44 | k + 2 | 0 |
| `fixed_to_integer_rounded k -x` | ones(k) | 2 to 24 | 5k + 46 | 11k + 112 | k + 9 | 0 |
| `fixed_to_integer_rounded k -x` | power(k) | 2 to 24 | 5k + 46 | 11k + 112 | k + 9 | 0 |
| `fixed_to_integer_rounded k -x` | alternating(k) | 2 to 24 | 5k + 46 | 11k + 112 | k + 9 | 0 |
| `fixed_to_integer_rounded k -x` | random(k, seed 1) | 2 to 24 | 5k + 46 | 11k + 112 | k + 9 | 0 |
| `fixed_to_integer_floored k -x` | ones(k) | 2 to 24 | 5k + 33 | 11k + 84 | k + 8 | 0 |
| `fixed_to_integer_floored k -x` | power(k) | 2 to 24 | 13k + 22 | 29k + 60 | 3k + 6 | 0 |
| `force_binary x 0` | ones(k) | 2 to 24 | 5k + 9 | 11k + 23 | 2k + 4 | 0 |
| `force_binary x 0` | power(k) | 2 to 24 | 5k + 9 | 11k + 23 | 2k + 4 | 0 |
| `force_binary x 0` | alternating(k) | 2 to 24 | 5k + 9 | 11k + 23 | 2k + 4 | 0 |
| `force_binary x 0` | random(k, seed 1) | 2 to 24 | 5k + 9 | 11k + 23 | 2k + 4 | 0 |
| `force_list force_boolean x 0` | ones(k) | 2 to 24 | 10k + 10 | 21k + 26 | k + 3 | 0 |
| `force_list force_boolean x 0` | alternating(k) | 2 to 24 | 10k + 10 | 21k + 26 | k + 3 | 0 |
| `loop_while (λl. l false (λh t. true)) (λl. l l (λh t. t)) x` | ones(k) | 2 to 24 | 14k + 10 | 30k + 26 | 2k + 4 | 0 |
| `loop_while_strict force_nothing (λl. l false (λh t. true)) (λl. l l (λh t. t)) x` | ones(k) | 2 to 24 | 16k + 13 | 35k + 34 | 3k + 6 | 0 |
| `loop_bounded (2k) (λl. l false (λh t. true)) (λl. l l (λh t. t)) x` | ones(k) | 2 to 24 | 14k + 12 | 31k + 31 | 3k + 6 | 0 |
| `loop_repeat k not true` | ones(k) | 2 to 24 | 3k + 5 | 7k + 15 | k + 2 | 0 |
| `loop_repeat_strict force_boolean k not true` | ones(k) | 2 to 24 | 9k + 6 | 21k + 18 | 3k + 3 | 0 |
| `loop_each x (λh s. s) false` | ones(k) | 2 to 24 | 9k + 9 | 19k + 24 | k + 3 | 0 |
| `loop_each_strict force_boolean x (λh s. s) false` | ones(k) | 2 to 24 | 13k + 15 | 28k + 38 | 2k + 5 | 0 |
| `state_sequence skip (… skip): k, to the right` | ones(k) | 2 to 24 | 3k - 1 | 8k + 1 | 2k | 0 |
| `state_sequence (… skip) skip: k, to the left` | ones(k) | 2 to 24 | 4k - 3 | 11k - 5 | 3k - 2 | 0 |
| `get the last of 4^k variables` | ones(k) | 1 to 5 | 5k + 1 | 10k + 6 | 1 | 0 |
| `set the last of 4^k variables, then get it` | ones(k) | 1 to 5 | 14k + 3 | 29k + 11 | k + 2 | 0 |
| `get the last of k variables in one tuple` | ones(k) | 2 to 24 | k + 2 | 2k + 8 | 1 | 0 |
| `escape_run (escape_sequence escape_skip (… escape_skip)): k, to the right` | ones(k) | 2 to 24 | 3k + 1 | 8k + 6 | 2k + 1 | 0 |
| `escape_run (escape_sequence escape_exit (k skips, to the right))` | ones(k) | 2 to 24 | 6 | 19 | 6 | 0 |
| `escape_run (escape_sequence (escape_sequence escape_exit …) escape_skip): k, to the left` | ones(k) | 2 to 24 | 3k + 3 | 8k + 11 | 3k + 2 | 0 |
| `escape_run (escape_while (λl. l false (λh t. true)) (escape_statement (λl. l l (λh t. t)))) x` | ones(k) | 2 to 24 | 16k + 14 | 35k + 37 | 4k + 7 | 0 |
| `k copies of v1 := v0, lazy` | ones(k) | 2 to 12 | 14k + 7 | 30k + 29 | 3k + 2 | 0 |
| `k copies of v1 := v0, strict` | ones(k) | 2 to 12 | 30k + 2 | 64k + 19 | 6k + 3 | 0 |
| `k copies of if v0 = 0 { v1 := v0 }, lazy` | ones(k) | 2 to 12 | 33k + 16 | 72k + 54 | 8k + 10 | 0 |
| `counter machine, r1 := r0 + r1 from r0 = k, threaded` | ones(k) | 2 to 12 | 43k + 21 | 93k + 57 | 5k + 7 | 0 |
| `counter machine, r1 := r0 + r1 from r0 = k, listed` | ones(k) | 2 to 12 | 69k + 50 | 147k + 114 | 8k + 7 | 0 |
