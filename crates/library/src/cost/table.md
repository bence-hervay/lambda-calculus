The machine ran with closed subterms shared, and garbage collected from 1048576 objects on, then whenever the heap has grown 3-fold.

| operation             |          n | numerals | machine β | instructions | thunks |
| :-------------------- | ---------: | :------- | --------: | -----------: | -----: |
| n + 1                 |         15 | church   |         3 |           41 |     16 |
| n + 1                 |         15 | binary   |        39 |          112 |     11 |
| n + 1                 |        255 | church   |         3 |          521 |    256 |
| n + 1                 |        255 | binary   |        71 |          200 |     19 |
| n + 1                 |       4095 | church   |         3 |         8201 |   4096 |
| n + 1                 |       4095 | binary   |       103 |          288 |     27 |
| n + 1                 | 4294967295 | binary   |       263 |          728 |     67 |
| n - 1                 |         16 | church   |        37 |          124 |     32 |
| n - 1                 |         16 | binary   |        43 |          116 |     11 |
| n - 1                 |        256 | church   |       517 |         1804 |    512 |
| n - 1                 |        256 | binary   |        75 |          204 |     19 |
| n - 1                 |       4096 | church   |      8197 |        28684 |   8192 |
| n - 1                 |       4096 | binary   |       107 |          292 |     27 |
| n - 1                 | 4294967296 | binary   |       267 |          732 |     67 |
| n + n                 |         15 | church   |         6 |           76 |     31 |
| n + n                 |         15 | binary   |        82 |          203 |     25 |
| n + n                 |        255 | church   |         6 |         1036 |    511 |
| n + n                 |        255 | binary   |       146 |          355 |     41 |
| n + n                 |       4095 | church   |         6 |        16396 |   8191 |
| n + n                 |       4095 | binary   |       210 |          507 |     57 |
| n + n                 | 4294967295 | binary   |       530 |         1267 |    137 |
| n × n                 |         15 | church   |        19 |          493 |    227 |
| n × n                 |         15 | binary   |       311 |          703 |     74 |
| n × n                 |        255 | church   |       259 |       130573 |  65027 |
| n × n                 |        255 | binary   |      1063 |         2311 |    234 |
| n × n                 |       4095 | binary   |      2263 |         4847 |    490 |
| n × n                 | 4294967295 | binary   |     14983 |        31447 |   3210 |
| compare n n           |         15 | church   |       654 |         1613 |    301 |
| compare n n           |         15 | binary   |        64 |          141 |     14 |
| compare n n           |        255 | church   |    133134 |       332573 |  66301 |
| compare n n           |        255 | binary   |       116 |          249 |     22 |
| compare n n           |       4095 | binary   |       168 |          357 |     30 |
| compare n n           | 4294967295 | binary   |       428 |          897 |     70 |
| n = n                 |         15 | church   |       654 |         1613 |    302 |
| n = n                 |         15 | binary   |        59 |          129 |     13 |
| n = n                 |        255 | church   |    133134 |       332573 |  66302 |
| n = n                 |        255 | binary   |       107 |          229 |     21 |
| n = n                 |       4095 | binary   |       155 |          329 |     29 |
| n = n                 | 4294967295 | binary   |       395 |          829 |     69 |
| n!                    |          3 | church   |       251 |          602 |     98 |
| n!                    |          3 | binary   |       229 |          513 |     55 |
| n!                    |          5 | church   |      8574 |        20776 |   3521 |
| n!                    |          5 | binary   |       466 |         1035 |    102 |
| n!                    |          7 | church   |    645661 |      1570408 | 274072 |
| n!                    |          7 | binary   |      1046 |         2282 |    225 |
| n!                    |         20 | binary   |     10958 |        23158 |   2304 |
| [n n n n] · [n n n n] |         15 | church   |       214 |         2263 |    934 |
| [n n n n] · [n n n n] |         15 | binary   |      1669 |         3579 |    356 |
| [n n n n] · [n n n n] |        255 | church   |      1174 |       522583 | 260134 |
| [n n n n] · [n n n n] |        255 | binary   |      4973 |        10511 |   1048 |
| [n n n n] · [n n n n] |       4095 | binary   |     10069 |        21155 |   2124 |
| [n n n n] · [n n n n] | 2147483647 | binary   |     58747 |       122406 |  12479 |
