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
| `binary_add x x (2k bits)` | ones(k) | 1 to 12 | 22k + 17 | 54k + 49 | 6k + 7 | 0 |
| `binary_add x x (2k bits)` | power(k) | 1 to 12 | 22k + 17 | 54k + 49 | 2k + 9 | 0 |
| `binary_add x x (2k bits)` | alternating(k) | 1 to 12 | 22k + 17 | 54k + 49 | 4k + 7 | 0 |
| `binary_add x x (2k bits)` | random(k, seed 1) | 1 to 12 | 22k + 17 | 54k + 49 | - | 0 |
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
| `binary_multiply x x (2k bits)` | ones(k) | 2 to 12 | 58k + 50 | 144k + 115 | 14k + 13 | 0 |
| `binary_multiply x x` | power(k) | 2 to 24 | 10k + 12 | 31k + 26 | 3k + 3 | 0 |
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
| `binary_power 1 x` | ones(k) | 2 to 24 | 47k + 11 | 101k + 34 | 7k + 6 | 0 |
| `binary_power 1 x` | power(k) | 2 to 24 | 28k + 30 | 60k + 75 | 4k + 9 | 0 |
| `binary_minimum x x` | ones(k) | 2 to 24 | 13k + 22 | 31k + 54 | 2k + 7 | 0 |
| `binary_minimum x x` | power(k) | 2 to 24 | 13k + 22 | 31k + 54 | 2k + 7 | 0 |
| `binary_minimum x x` | alternating(k) | 2 to 24 | 13k + 22 | 31k + 54 | 2k + 7 | 0 |
| `binary_minimum x x` | random(k, seed 1) | 2 to 24 | 13k + 22 | 31k + 54 | 2k + 7 | 0 |
| `binary_maximum x x` | ones(k) | 2 to 24 | 13k + 22 | 31k + 54 | 2k + 7 | 0 |
| `binary_maximum x x` | power(k) | 2 to 24 | 13k + 22 | 31k + 54 | 2k + 7 | 0 |
| `binary_maximum x x` | alternating(k) | 2 to 24 | 13k + 22 | 31k + 54 | 2k + 7 | 0 |
| `binary_maximum x x` | random(k, seed 1) | 2 to 24 | 13k + 22 | 31k + 54 | 2k + 7 | 0 |
| `binary_square_root x (2k bits)` | ones(k) | 2 to 20 | (17k² + 159k - 10) / 2 | 18k² + 175k - 1 | (5k² + 43k + 10) / 2 | 0 |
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
| `take k x` | ones(k) | 2 to 24 | 8k + 4 | 22k + 14 | 2k + 1 | 0 |
| `take k x` | alternating(k) | 2 to 24 | 8k + 4 | 22k + 16 | 2k + 1 | 0 |
| `take k x` | random(k, seed 1) | 2 to 24 | 8k + 4 | - | 2k + 1 | 0 |
| `drop k x` | ones(k) | 2 to 24 | 5k + 4 | 11k + 12 | k + 1 | 0 |
| `drop k x` | alternating(k) | 2 to 24 | 5k + 4 | 11k + 12 | k + 1 | 0 |
| `drop k x` | random(k, seed 1) | 2 to 24 | 5k + 4 | 11k + 12 | k + 1 | 0 |
| `vector_dot_with same same true x x` | ones(k) | 2 to 24 | 24k + 10 | 53k + 28 | 7k + 6 | 0 |
| `vector_dot_with same same true x x` | alternating(k) | 2 to 24 | 24k + 10 | 53k + 28 | 7k + 6 | 0 |
| `vector_dot_with same same true x x` | random(k, seed 1) | 2 to 24 | 24k + 10 | 53k + 28 | 7k + 6 | 0 |
| `vector_argmax_with before x` | ones(k) | 2 to 24 | 16k + 1 | 34k + 7 | 4k | 0 |
| `binary_vector_dot x x (2 entries of 2k bits)` | ones(k) | 2 to 8 | 152k + 148 | 344k + 333 | 32k + 30 | 0 |
| `binary_vector_argmax x (4 entries)` | ones(k) | 2 to 16 | 35k + 99 | 71k + 219 | 4k + 25 | 0 |
| `binary_vector_argmax x (4 entries)` | alternating(k) | 2 to 16 | 35k + 99 | - | 4k + 25 | 0 |
| `binary_vector_argmax x (4 entries)` | random(k, seed 1) | 2 to 16 | 35k + 99 | - | 4k + 25 | 0 |
| `integer_vector_dot x x (2 entries of 2k bits)` | ones(k) | 2 to 8 | 152k + 183 | 344k + 412 | 32k + 35 | 0 |
| `integer_vector_argmax x (4 entries)` | ones(k) | 2 to 16 | 13k + 113 | 27k + 245 | 2k + 26 | 0 |
| `integer_vector_argmax x (4 entries)` | alternating(k) | 2 to 16 | 13k + 113 | 27k + 245 | 2k + 26 | 0 |
| `integer_vector_argmax x (4 entries)` | random(k, seed 1) | 2 to 16 | 13k + 113 | 27k + 245 | 2k + 26 | 0 |
| `fixed_vector_dot 2k x x (2 entries of 2k bits)` | ones(k) | 2 to 8 | 162k + 222 | 358k + 495 | 34k + 40 | 0 |
| `fixed_vector_positive_part x` | ones(k) | 2 to 24 | 15k + 7 | 41k + 27 | 3k + 4 | 0 |
| `fixed_vector_positive_part x` | alternating(k) | 2 to 24 | 15k + 7 | - | 3k + 4 | 0 |
| `fixed_vector_positive_part x` | random(k, seed 1) | 2 to 24 | 15k + 7 | - | 3k + 4 | 0 |
| `fixed_vector_add x x (2 entries of 2k bits)` | ones(k) | 1 to 12 | 44k + 86 | 108k + 220 | 12k + 17 | 0 |
| `fixed_vector_add x x (2 entries of 2k bits)` | alternating(k) | 1 to 12 | 44k + 86 | 108k + 220 | 8k + 19 | 0 |
| `fixed_vector_add x x (2 entries of 2k bits)` | random(k, seed 1) | 1 to 12 | 44k + 86 | 108k + 220 | - | 0 |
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
| `binary_matrix_apply x v (2 × 2 of 2k bits)` | ones(k) | 2 to 8 | 296k + 335 | 668k + 757 | 60k + 63 | 0 |
| `binary_matrix_multiply x x (2 × 2 of 2k bits)` | ones(k) | 2 to 8 | 488k + 612 | 1108k + 1385 | 100k + 105 | 0 |
| `integer_matrix_apply x v (2 × 2 of 2k bits)` | ones(k) | 2 to 8 | 296k + 463 | 668k + 1039 | 60k + 87 | 0 |
| `integer_matrix_multiply x x (2 × 2 of 2k bits)` | ones(k) | 2 to 8 | 488k + 865 | 1108k + 1940 | 100k + 149 | 0 |
| `fixed_matrix_apply 2k x v (2 × 2 of 2k bits)` | ones(k) | 2 to 8 | 316k + 558 | 696k + 1243 | 64k + 101 | 0 |
| `fixed_matrix_multiply 2k x x (2 × 2 of 2k bits)` | ones(k) | 2 to 8 | 528k + 1070 | 1164k + 2380 | 108k + 177 | 0 |
| `trie_get x (trie_constant true)` | ones(k) | 1 to 24 | 6k + 10 | 13k + 26 | k + 4 | 0 |
| `trie_get x (trie_constant true)` | power(k) | 1 to 24 | 6k + 10 | 13k + 26 | k + 4 | 0 |
| `trie_get x (trie_constant true)` | alternating(k) | 1 to 24 | 6k + 10 | 13k + 26 | k + 4 | 0 |
| `trie_get x (trie_constant true)` | random(k, seed 1) | 1 to 24 | 6k + 10 | 13k + 26 | k + 4 | 0 |
| `trie_get x (trie_set x false (trie_constant true))` | ones(k) | 1 to 24 | 21k + 27 | 45k + 64 | 4k + 9 | 0 |
| `trie_get x (trie_set x false (trie_constant true))` | power(k) | 1 to 24 | 21k + 27 | 45k + 64 | 4k + 9 | 0 |
| `trie_get x (trie_set x false (trie_constant true))` | alternating(k) | 1 to 24 | 21k + 27 | 45k + 64 | 4k + 9 | 0 |
| `trie_get x (trie_set x false (trie_constant true))` | random(k, seed 1) | 1 to 24 | 21k + 27 | 45k + 64 | 4k + 9 | 0 |
| `trie_get x (trie_set_strict x false (trie_constant true))` | ones(k) | 1 to 24 | 20k + 27 | 42k + 64 | 3k + 9 | 0 |
| `trie_get x (trie_set_strict x false (trie_constant true))` | power(k) | 1 to 24 | 20k + 27 | 42k + 64 | 3k + 9 | 0 |
| `trie_get x (trie_set_strict x false (trie_constant true))` | alternating(k) | 1 to 24 | 20k + 27 | 42k + 64 | 3k + 9 | 0 |
| `trie_get x (trie_set_strict x false (trie_constant true))` | random(k, seed 1) | 1 to 24 | 20k + 27 | 42k + 64 | 3k + 9 | 0 |
| `trie_get x (trie_modify x not (trie_constant true))` | ones(k) | 1 to 24 | 21k + 30 | 45k + 71 | 4k + 10 | 0 |
| `trie_get x (trie_modify x not (trie_constant true))` | power(k) | 1 to 24 | 21k + 30 | 45k + 71 | 4k + 10 | 0 |
| `trie_get x (trie_modify x not (trie_constant true))` | alternating(k) | 1 to 24 | 21k + 30 | 45k + 71 | 4k + 10 | 0 |
| `trie_get x (trie_modify x not (trie_constant true))` | random(k, seed 1) | 1 to 24 | 21k + 30 | 45k + 71 | 4k + 10 | 0 |
| `integer_add x x (2k bits)` | ones(k) | 1 to 12 | 22k + 28 | 54k + 76 | 6k + 8 | 0 |
| `integer_add x x (2k bits)` | power(k) | 1 to 12 | 22k + 28 | 54k + 76 | 2k + 10 | 0 |
| `integer_add x x (2k bits)` | alternating(k) | 1 to 12 | 22k + 28 | 54k + 76 | 4k + 8 | 0 |
| `integer_add x x (2k bits)` | random(k, seed 1) | 1 to 12 | 22k + 28 | 54k + 76 | - | 0 |
| `integer_add -x -x (2k bits)` | ones(k) | 1 to 12 | 22k + 28 | 54k + 76 | 6k + 8 | 0 |
| `integer_add -x -x (2k bits)` | power(k) | 1 to 12 | 22k + 28 | 54k + 76 | 2k + 10 | 0 |
| `integer_add -x -x (2k bits)` | alternating(k) | 1 to 12 | 22k + 28 | 54k + 76 | 4k + 8 | 0 |
| `integer_add -x -x (2k bits)` | random(k, seed 1) | 1 to 12 | 22k + 28 | 54k + 76 | - | 0 |
| `integer_add x -x (2k bits)` | ones(k) | 1 to 12 | 27k + 29 | 55k + 69 | 5k + 7 | 0 |
| `integer_add x -x (2k bits)` | power(k) | 1 to 12 | 27k + 29 | 55k + 69 | 5k + 7 | 0 |
| `integer_add x -x (2k bits)` | alternating(k) | 1 to 12 | 27k + 29 | 55k + 69 | 5k + 7 | 0 |
| `integer_add x -x (2k bits)` | random(k, seed 1) | 1 to 12 | 27k + 29 | 55k + 69 | 5k + 7 | 0 |
| `integer_subtract x x (2k bits)` | ones(k) | 1 to 12 | 27k + 36 | 55k + 84 | 5k + 8 | 0 |
| `integer_subtract x x (2k bits)` | power(k) | 1 to 12 | 27k + 36 | 55k + 84 | 5k + 8 | 0 |
| `integer_subtract x x (2k bits)` | alternating(k) | 1 to 12 | 27k + 36 | 55k + 84 | 5k + 8 | 0 |
| `integer_subtract x x (2k bits)` | random(k, seed 1) | 1 to 12 | 27k + 36 | 55k + 84 | 5k + 8 | 0 |
| `integer_difference x x (2k bits)` | ones(k) | 1 to 12 | 27k + 19 | 55k + 49 | 5k + 7 | 0 |
| `integer_difference x x (2k bits)` | power(k) | 1 to 12 | 27k + 19 | 55k + 49 | 5k + 7 | 0 |
| `integer_difference x x (2k bits)` | alternating(k) | 1 to 12 | 27k + 19 | 55k + 49 | 5k + 7 | 0 |
| `integer_difference x x (2k bits)` | random(k, seed 1) | 1 to 12 | 27k + 19 | 55k + 49 | 5k + 7 | 0 |
| `integer_multiply -x x (2k bits)` | ones(k) | 2 to 12 | 58k + 62 | 144k + 145 | 14k + 15 | 0 |
| `integer_multiply -x x` | power(k) | 2 to 24 | 10k + 24 | 31k + 56 | 3k + 5 | 0 |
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
| `accumulator_add_prepared x acc (x of 2k bits, acc of 81)` | ones(k) | 1 to 12 | 39k + 45 | 83k + 354 | 10k + 18 | 0 |
| `accumulator_add_prepared x acc (x of 2k bits, acc of 81)` | power(k) | 1 to 12 | 39k + 45 | 83k + 354 | 10k + 17 | 0 |
| `accumulator_add_prepared x acc (x of 2k bits, acc of 81)` | alternating(k) | 1 to 12 | 39k + 45 | 83k + 354 | 10k + 17 | 0 |
| `accumulator_add_prepared x acc (x of 2k bits, acc of 81)` | random(k, seed 1) | 1 to 12 | 39k + 45 | 83k + 354 | - | 0 |
| `accumulator_add_prepared 181 acc (acc of 2k bits)` | power(k) | 6 to 20 | 201 | 6k + 440 | 58 | 0 |
| `accumulator_add_prepared 181 acc (acc of 2k bits)` | alternating(k) | 6 to 20 | 211 | 6k + 461 | 59 | 0 |
| `accumulator_subtract_prepared 181 acc (acc of 2k bits)` | ones(k) | 6 to 20 | 201 | 6k + 440 | 58 | 0 |
| `accumulator_subtract_prepared 181 acc (acc of 2k bits)` | alternating(k) | 6 to 20 | 211 | 6k + 461 | 59 | 0 |
| `accumulator_add acc 181 (acc of 2k bits)` | power(k) | 6 to 20 | 93 | 6k + 207 | 17 | 0 |
| `accumulator_add acc 181 (acc of 2k bits)` | alternating(k) | 6 to 20 | 122 | 6k + 270 | 24 | 0 |
| `accumulator_subtract acc 181 (acc of 2k bits)` | ones(k) | 6 to 20 | 93 | 6k + 207 | 17 | 0 |
| `accumulator_subtract acc 181 (acc of 2k bits)` | alternating(k) | 6 to 20 | 122 | 6k + 270 | 24 | 0 |
| `accumulator_add acc x (x of 2k bits, acc of 81)` | ones(k) | 1 to 12 | 18k + 21 | 38k + 301 | 3k + 5 | 0 |
| `accumulator_add acc x (x of 2k bits, acc of 81)` | power(k) | 1 to 12 | 18k + 21 | 38k + 301 | 3k + 5 | 0 |
| `accumulator_add acc x (x of 2k bits, acc of 81)` | alternating(k) | 1 to 12 | 18k + 21 | 38k + 301 | 3k + 5 | 0 |
| `accumulator_add acc x (x of 2k bits, acc of 81)` | random(k, seed 1) | 1 to 12 | 18k + 21 | 38k + 301 | 3k + 5 | 0 |
| `accumulator_value x (2k bits)` | ones(k) | 1 to 12 | 16k + 15 | 43k + 40 | 3k + 4 | 0 |
| `accumulator_value x (2k bits)` | power(k) | 1 to 12 | 16k + 15 | 43k + 40 | 3k + 4 | 0 |
| `accumulator_value x (2k bits)` | alternating(k) | 1 to 12 | 16k + 15 | 43k + 40 | 3k + 4 | 0 |
| `accumulator_value x (2k bits)` | random(k, seed 1) | 1 to 12 | 16k + 15 | 43k + 40 | - | 0 |
| `accumulator_multiplier 181 y acc (y of 2k bits, acc of 81)` | ones(k) | 1 to 12 | 56k + 463 | 121k + 1242 | 10k + 118 | 0 |
| `accumulator_multiplier 181 y acc (y of 2k bits, acc of 81)` | alternating(k) | 1 to 12 | 56k + 232 | 121k + 751 | 9k + 71 | 0 |
| `accumulator_multiplier x 181 acc (x of 2k bits, acc of 81)` | ones(k) | 2 to 12 | 123k + 294 | 260k + 889 | 29k + 69 | 0 |
| `accumulator_multiplier x 181 acc (x of 2k bits, acc of 81)` | power(k) | 2 to 12 | 123k + 277 | 260k + 854 | 29k + 68 | 0 |
| `accumulator_multiplier x 181 acc (x of 2k bits, acc of 81)` | alternating(k) | 2 to 12 | 123k + 277 | 260k + 854 | 29k + 68 | 0 |
| `accumulator_multiplier 181 181 acc (acc of 2k bits)` | power(k) | 10 to 24 | 779 | 6k + 1669 | 185 | 0 |
| `accumulator_multiplier 181 181 acc (acc of 2k bits)` | alternating(k) | 10 to 24 | 807 | 6k + 1725 | 185 | 0 |
| `map (accumulator_dot u) (k vectors of 8 entries of 8 bits)` | ones(k) | 1 to 8 | 1834k + 4402 | 3919k + 9266 | 268k + 1062 | 0 |
| `accumulator_drop_digits k x (x of 2k bits)` | ones(k) | 1 to 16 | 9k + 24 | 19k + 60 | k + 5 | 0 |
| `accumulator_drop_digits k x (x of 2k bits)` | power(k) | 1 to 16 | 9k + 24 | 19k + 60 | k + 5 | 0 |
| `accumulator_drop_digits k x (x of 2k bits)` | alternating(k) | 1 to 16 | 9k + 24 | 19k + 60 | k + 5 | 0 |
| `accumulator_top 2k x (x of 2k bits)` | ones(k) | 1 to 16 | 42k + 59 | 99k + 139 | 11k + 11 | 0 |
| `accumulator_top 2k x (x of 2k bits)` | power(k) | 1 to 16 | 42k + 59 | 99k + 139 | 11k + 11 | 0 |
| `accumulator_top 2k x (x of 2k bits)` | alternating(k) | 1 to 16 | 42k + 59 | 99k + 139 | 11k + 11 | 0 |
| `accumulator_ternary_four_rows m v (64k rows of 60 ternary)` | ones(k) | 1 to 6 | 62578k + 122500 | 133765k + 256541 | 6137k + 21031 | 0 |
| `accumulator_ternary_five_rows m v (64k rows of 60 ternary)` | ones(k) | 1 to 6 | 54759k + 162798 | 117097k + 341578 | 5107k + 28398 | 0 |
| `accumulator_tabled_rows m v (64k rows of 4, 64 magnitudes a column)` | ones(k) | 1 to 8 | 55113k + 84233 | 120163k + 176819 | 6729k + 20853 | 0 |
| `accumulator_digit_rows m v (64k rows of 4, twelve-bit weights)` | ones(k) | 1 to 8 | 94959k + 33858 | 205138k + 70996 | 13508k + 8397 | - |
| `accumulator_multiplier_rows m v (64k rows of 4, twelve-bit weights)` | ones(k) | 1 to 8 | 88694k + 3472 | 194746k + 7391 | 11881k + 782 | - |
| `accumulator_lookup_rows m v (64k rows of 4, twelve-bit weights)` | ones(k) | 1 to 8 | 73231k + 32523 | 160548k + 68040 | 9338k + 8077 | 0 |
| `accumulator_lookup_wide_rows m v (64k rows of 4, fourteen-bit weights)` | ones(k) | 1 to 8 | 118284k + 32828 | 256099k + 68679 | 16046k + 8153 | - |
| `map (accumulator_digit_rows m) (k vectors, m of 64 rows of 4)` | ones(k) | 1 to 12 | 103066k + 25763 | 222875k + 53292 | 17046k + 4862 | - |
| `accumulator_digit_rows m v (16 rows of 4, activations of 2k bits)` | ones(k) | 8 to 32 | 3544k + 23359 | 7574k + 49616 | 792k + 4022 | 0 |
| `accumulator_digit_rows m v (16 rows of 4, activations of 2k bits)` | alternating(k) | 8 to 32 | 3594k + 22078 | 7674k + 46949 | 780k + 3871 | 0 |
| `fixed_multiply_rounded 2k -x x (2k bits)` | ones(k) | 2 to 12 | 68k + 100 | 158k + 227 | 16k + 21 | 0 |
| `fixed_multiply_rounded k -x x` | power(k) | 2 to 24 | 15k + 65 | 38k + 145 | 4k + 13 | 0 |
| `fixed_multiply_floored 2k -x x (2k bits)` | ones(k) | 2 to 12 | 68k + 92 | 158k + 210 | 16k + 20 | 0 |
| `fixed_multiply_floored k -x x` | power(k) | 2 to 24 | 39k + 25 | 92k + 57 | 10k + 6 | 0 |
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
| `set the last of 4^k variables, then get it` | ones(k) | 1 to 5 | 14k - 1 | 29k + 3 | k + 2 | 0 |
| `get the last of k variables in one tuple` | ones(k) | 2 to 24 | k + 2 | 2k + 8 | 1 | 0 |
| `escape_run (escape_sequence escape_skip (… escape_skip)): k, to the right` | ones(k) | 2 to 24 | 3k + 1 | 8k + 6 | 2k + 1 | 0 |
| `escape_run (escape_sequence escape_exit (k skips, to the right))` | ones(k) | 2 to 24 | 6 | 19 | 6 | 0 |
| `escape_run (escape_sequence (escape_sequence escape_exit …) escape_skip): k, to the left` | ones(k) | 2 to 24 | 3k + 3 | 8k + 11 | 3k + 2 | 0 |
| `escape_run (escape_while (λl. l false (λh t. true)) (escape_statement (λl. l l (λh t. t)))) x` | ones(k) | 2 to 24 | 16k + 14 | 35k + 37 | 4k + 7 | 0 |
| `k copies of v1 := v0, lazy` | ones(k) | 2 to 12 | 10k + 7 | 22k + 29 | 3k + 2 | 0 |
| `k copies of v1 := v0, strict` | ones(k) | 2 to 12 | 26k + 2 | 56k + 19 | 6k + 3 | 0 |
| `k copies of if v0 = 0 { v1 := v0 }, lazy` | ones(k) | 2 to 12 | 29k + 16 | 64k + 54 | 8k + 10 | 0 |
| `a[i] := 1; x := a[i] for i of k bits, strict` | ones(k) | 2 to 12 | 33k + 197 | 71k + 445 | 7k + 58 | 0 |
| `a[i] := 1; x := a[i] for i of k bits, lazy` | ones(k) | 2 to 12 | 21k + 113 | 45k + 262 | 4k + 32 | 0 |
| `counter machine, r1 := r0 + r1 from r0 = k, threaded` | ones(k) | 2 to 12 | 39k + 21 | 85k + 57 | 5k + 7 | 0 |
| `counter machine, r1 := r0 + r1 from r0 = k, listed` | ones(k) | 2 to 12 | 65k + 50 | 139k + 114 | 8k + 7 | 0 |
| `model_forward_hard (reversal with its block k times) tokens` | ones(k) | 2 to 6 | 24427k - 810 | 51409k - 1604 | 3170k + 136 | 0 |
| `model_forward_hard (reversal with its block k times) tokens` | power(k) | 2 to 6 | 24515k - 905 | 51601k - 1834 | 3182k + 129 | 0 |
| `model_forward_hard (reversal with its block k times) tokens` | alternating(k) | 2 to 6 | 24427k - 832 | 51409k - 1657 | 3170k + 135 | 0 |
| `model_forward_hard (indirection with its block k times) tokens` | ones(k) | 2 to 6 | 22883k - 810 | 48210k - 1604 | 3053k + 136 | 0 |
| `model_forward_hard (indirection with its block k times) tokens` | power(k) | 2 to 6 | 23403k - 894 | 49279k - 1821 | 3092k + 130 | 0 |
| `model_forward_hard (indirection with its block k times) tokens` | alternating(k) | 2 to 6 | 22887k - 832 | 48214k - 1657 | 3053k + 135 | 0 |
| `model_generate_hard s period 0 n tokens` | ones(k) | 1 to 8 | 12302k + 335 | - | 2063k + 136 | 0 |
| `model_generate_hard s period 0 n tokens` | alternating(k) | 1 to 8 | 12298k + 329 | - | 2063k + 135 | 0 |
| `token_decode doubling (k × aa)` | ones(k) | 1 to 24 | 67k + 21 | 147k + 81 | 5k + 9 | 0 |
| `token_start doubling (k × a)` | ones(k) | 1 to 24 | 67k + 19 | 142k + 74 | 8k + 5 | 0 |
| `token_start characters (k × é)` | ones(k) | 1 to 24 | 200k - 7 | 413k + 37 | 17k + 9 | 0 |
| `token_decode (2^k + 3 tokens) (8 × aa)` | ones(k) | 8 to 13 | 32k + 301 | 64k + 745 | 49 | 0 |
| `token_encode (2^k + 3 tokens) aaaaaaaa` | ones(k) | 8 to 13 | 53k + 6690 | 111k + 13924 | 2k + 972 | 0 |
| `split_pieces (llama3) (k × line)` | ones(k) | 1 to 16 | 4976k + 131 | 10577k + 520 | 552k + 60 | 0 |
| `map (token_encode prose) (pieces of k × line)` | ones(k) | 1 to 12 | 36696k + 65 | 77218k + 569 | 5940k + 40 | 0 |
| `utf8_repair (k × line)` | ones(k) | 1 to 16 | 2876k + 31 | 6056k + 423 | 469k + 29 | 0 |
| `blc_from_bytes (k × line)` | ones(k) | 1 to 16 | 1328k + 6 | 3233k + 21 | 270k + 3 | 0 |
| `blc_to_bytes (k × line)` | ones(k) | 1 to 16 | 1886k + 27 | 4548k + 73 | 405k + 15 | 0 |
| `life_step x (side 2k)` | ones(k) | 1 to 8 | 98k² + 176k + 31 | 214k² + 374k + 81 | 2k² + 20k + 15 | 0 |
| `life_step x (side 2k)` | power(k) | 1 to 8 | 98k² + 176k + 31 | 214k² + 374k + 81 | 2k² + 20k + 15 | 0 |
| `life_step x (side 2k)` | alternating(k) | 1 to 8 | 98k² + 176k + 31 | 214k² + 374k + 81 | 2k² + 20k + 15 | 0 |
| `life_step x (side 2k)` | random(k, seed 1) | 1 to 8 | 98k² + 176k + 31 | 214k² + 374k + 81 | 2k² + 20k + 15 | 0 |
| `life_step x (side 2k)` | random(k, seed 2) | 1 to 8 | 98k² + 176k + 31 | 214k² + 374k + 81 | 2k² + 20k + 15 | 0 |
| `life_run 2 x (side 2k)` | ones(k) | 1 to 8 | 158k² + 276k + 68 | 338k² + 584k + 160 | 6k² + 34k + 25 | 0 |
| `life_run 2 x (side 2k)` | power(k) | 1 to 8 | 158k² + 276k + 68 | 338k² + 584k + 160 | 6k² + 34k + 25 | 0 |
| `life_run 2 x (side 2k)` | alternating(k) | 1 to 8 | 158k² + 276k + 68 | 338k² + 584k + 160 | 6k² + 34k + 25 | 0 |
| `life_run 2 x (side 2k)` | random(k, seed 1) | 1 to 8 | 158k² + 276k + 68 | 338k² + 584k + 160 | 6k² + 34k + 25 | 0 |
| `life_run 2 x (side 2k)` | random(k, seed 2) | 1 to 8 | 158k² + 276k + 68 | 338k² + 584k + 160 | 6k² + 34k + 25 | 0 |
| `life_run 4 x (side 2k)` | ones(k) | 1 to 8 | 274k² + 484k + 106 | 570k² + 1008k + 244 | 6k² + 54k + 35 | 0 |
| `life_run 4 x (side 2k)` | power(k) | 1 to 8 | 274k² + 484k + 106 | 570k² + 1008k + 244 | 6k² + 54k + 35 | 0 |
| `life_run 4 x (side 2k)` | alternating(k) | 1 to 8 | 274k² + 484k + 106 | 570k² + 1008k + 244 | 6k² + 54k + 35 | 0 |
| `life_run 4 x (side 2k)` | random(k, seed 1) | 1 to 8 | 274k² + 484k + 106 | 570k² + 1008k + 244 | 6k² + 54k + 35 | 0 |
| `life_run 4 x (side 2k)` | random(k, seed 2) | 1 to 8 | 274k² + 484k + 106 | 570k² + 1008k + 244 | 6k² + 54k + 35 | 0 |
| `life_step_small x (one live cell)` | power(k) | 2 to 9 | 79k² + 11k + 22 | 175k² + 28k + 54 | 26k² - 2k + 2 | 0 |
| `life_step_small x (all alive)` | ones(k) | 2 to 9 | 105k² - 13k + 14 | 236k² - 32k + 38 | 26k² - 2k + 2 | 0 |
| `display_write (side 2^k - 1, the last pixel)` | ones(k) | 1 to 6 | 14k + 6 | k² + 65k + 1 | k + 4 | 0 |
| `display_write (side 2^k - 1, the last pixel)` | power(k) | 1 to 6 | 14k + 6 | - | - | 0 |
| `display_write (side 2^k - 1, the last pixel)` | random(k, seed 1) | 1 to 6 | 14k + 6 | - | - | 0 |
| `display_write (pixels of size k, 3 x 3, the middle pixel)` | ones(k) | 2 to 8 | 34 | - | - | 0 |
| `display_write (pixels of size k, 3 x 3, the middle pixel)` | power(k) | 2 to 8 | 34 | - | - | 0 |
| `display_write (pixels of size k, 3 x 3, the middle pixel)` | random(k, seed 1) | 2 to 8 | 34 | - | - | 0 |
| `display_run (k writes to the last pixel of 7 x 7)` | ones(k) | 1 to 8 | 38k + 3 | - | - | 0 |
| `display_run (k writes to the last pixel of 7 x 7)` | power(k) | 1 to 8 | 38k + 3 | - | - | 0 |
| `display_run (k writes to the last pixel of 7 x 7)` | random(k, seed 1) | 1 to 8 | 38k + 3 | 76k + 206 | 8 | 0 |
| `display_text_append (an empty page of one cell, n bytes)` | ones(k) | 2 to 9 | 250k - 6 | 518k + 273 | 19k + 11 | 0 |
| `display_text_append (a page of one cell after n bytes, one more)` | ones(k) | 1 to 8 | 294 | 896 | 34 | 0 |
| `display_text_glyphs (n bytes)` | ones(k) | 1 to 8 | 51k + 34 | 108k + 124 | 3k + 12 | 0 |
| `display_text_run (an empty page of one cell, k pieces of a byte)` | ones(k) | 1 to 8 | 309k - 37 | 640k + 210 | 24k + 10 | 0 |
| `display_interleaved_append (an empty page of one cell n pixels wide, a glyph)` | ones(k) | 1 to 7 | 107k + 197 | - | - | 0 |
| `display_interleaved_append (an empty page of one cell 2n pixels high, a glyph)` | ones(k) | 1 to 7 | 56k + 273 | - | - | 0 |
| `display_interleaved_append (a page of one cell n × 2n with a glyph, a line feed)` | ones(k) | 1 to 7 | 42k² + 52k + 185 | - | - | 0 |
| `display_interleaved_draw (a canvas n pixels wide and one high, its last pixel)` | ones(k) | 1 to 7 | 36k + 109 | - | - | 0 |
| `display_interleaved_draw (a canvas one pixel wide and 2n high, its last pixel)` | ones(k) | 1 to 7 | 68k + 108 | - | - | 0 |
| `display_interleaved_draw (a canvas n × 2n, every pixel)` | ones(k) | 1 to 7 | 107k³ + 119k² + 27k + 29 | - | - | 0 |
| `display_life_show (a dead board, side n)` | ones(k) | 1 to 12 | 18k² + 28k + 32 | - | - | 0 |
| `display_life_run 1 (a dead board, side 2k)` | ones(k) | 1 to 8 | 238k² + 288k + 97 | - | - | 0 |
| `display_life_run k (a dead board, side 8)` | ones(k) | 1 to 8 | 3625k + 1432 | 7350k + 3090 | 126k + 100 | 0 |
