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
| n + n                 |         15 | binary   |        61 |          157 |     19 |
| n + n                 |        255 | church   |         6 |         1036 |    511 |
| n + n                 |        255 | binary   |       105 |          265 |     31 |
| n + n                 |       4095 | church   |         6 |        16396 |   8191 |
| n + n                 |       4095 | binary   |       149 |          373 |     43 |
| n + n                 | 4294967295 | binary   |       369 |          913 |    103 |
| n × n                 |         15 | church   |        19 |          493 |    227 |
| n × n                 |         15 | binary   |       190 |          460 |     56 |
| n × n                 |        255 | church   |       259 |       130573 |  65027 |
| n × n                 |        255 | binary   |       326 |          796 |     96 |
| n × n                 |       4095 | binary   |       462 |         1132 |    136 |
| n × n                 | 4294967295 | binary   |      1142 |         2812 |    336 |
| compare n n           |         15 | church   |       140 |          345 |     61 |
| compare n n           |         15 | binary   |        64 |          141 |     14 |
| compare n n           |        255 | church   |      2060 |         5145 |   1021 |
| compare n n           |        255 | binary   |       116 |          249 |     22 |
| compare n n           |       4095 | binary   |       168 |          357 |     30 |
| compare n n           | 4294967295 | binary   |       428 |          897 |     70 |
| n = n                 |         15 | church   |       140 |          345 |     62 |
| n = n                 |         15 | binary   |        59 |          129 |     13 |
| n = n                 |        255 | church   |      2060 |         5145 |   1022 |
| n = n                 |        255 | binary   |       107 |          229 |     21 |
| n = n                 |       4095 | binary   |       155 |          329 |     29 |
| n = n                 | 4294967295 | binary   |       395 |          829 |     69 |
| n!                    |          3 | church   |       251 |          602 |     98 |
| n!                    |          3 | binary   |       185 |          419 |     39 |
| n!                    |          5 | church   |      8574 |        20776 |   3521 |
| n!                    |          5 | binary   |       371 |          837 |     69 |
| n!                    |          7 | church   |    645661 |      1570408 | 274072 |
| n!                    |          7 | binary   |       798 |         1789 |    170 |
| n!                    |         20 | binary   |      7969 |        17239 |   1578 |
| [n n n n] · [n n n n] |         15 | church   |       214 |         2263 |    934 |
| [n n n n] · [n n n n] |         15 | binary   |      1081 |         2385 |    234 |
| [n n n n] · [n n n n] |        255 | church   |      1174 |       522583 | 260134 |
| [n n n n] · [n n n n] |        255 | binary   |      1817 |         4005 |    406 |
| [n n n n] · [n n n n] |       4095 | binary   |      2553 |         5625 |    578 |
| [n n n n] · [n n n n] | 2147483647 | binary   |      6049 |        13320 |   1395 |
