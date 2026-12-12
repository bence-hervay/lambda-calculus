Normal order was measured at the smaller numbers only, where it finishes within 20000 beta-steps; a dash stands where it was not asked.

| operation             |          n | numerals | normal-order β | substitutions | result nodes |
| :-------------------- | ---------: | :------- | -------------: | ------------: | -----------: |
| n + 1                 |         15 | church   |              3 |            17 |           35 |
| n + 1                 |         15 | binary   |             39 |            35 |           29 |
| n + 1                 |        255 | church   |              3 |           257 |          515 |
| n + 1                 |        255 | binary   |             71 |            63 |           49 |
| n + 1                 |       4095 | church   |              3 |          4097 |         8195 |
| n + 1                 |       4095 | binary   |            103 |            91 |           69 |
| n + 1                 | 4294967295 | binary   |            263 |           231 |          169 |
| n - 1                 |         16 | church   |             37 |            51 |           33 |
| n - 1                 |         16 | binary   |             43 |            39 |           24 |
| n - 1                 |        256 | church   |            517 |           771 |          513 |
| n - 1                 |        256 | binary   |             75 |            67 |           44 |
| n - 1                 |       4096 | church   |              - |             - |         8193 |
| n - 1                 |       4096 | binary   |            107 |            95 |           64 |
| n - 1                 | 4294967296 | binary   |            267 |           235 |          164 |
| n + n                 |         15 | church   |              6 |            34 |           63 |
| n + n                 |         15 | binary   |             82 |           153 |           29 |
| n + n                 |        255 | church   |              6 |           514 |         1023 |
| n + n                 |        255 | binary   |            146 |           273 |           49 |
| n + n                 |       4095 | church   |              6 |          8194 |        16383 |
| n + n                 |       4095 | binary   |            210 |           393 |           69 |
| n + n                 | 4294967295 | binary   |            530 |           993 |          169 |
| n × n                 |         15 | church   |             33 |           257 |          453 |
| n × n                 |         15 | binary   |            544 |           882 |           44 |
| n × n                 |        255 | church   |              - |             - |       130053 |
| n × n                 |        255 | binary   |           2106 |          3484 |           84 |
| n × n                 |       4095 | binary   |              - |             - |          124 |
| n × n                 | 4294967295 | binary   |              - |             - |          324 |
| compare n n           |         15 | church   |            654 |           680 |            4 |
| compare n n           |         15 | binary   |             64 |            89 |            4 |
| compare n n           |        255 | church   |              - |             - |            4 |
| compare n n           |        255 | binary   |            116 |           161 |            4 |
| compare n n           |       4095 | binary   |            168 |           233 |            4 |
| compare n n           | 4294967295 | binary   |            428 |           593 |            4 |
| n = n                 |         15 | church   |            654 |           681 |            3 |
| n = n                 |         15 | binary   |             59 |            60 |            3 |
| n = n                 |        255 | church   |              - |             - |            3 |
| n = n                 |        255 | binary   |            107 |           108 |            3 |
| n = n                 |       4095 | binary   |            155 |           156 |            3 |
| n = n                 | 4294967295 | binary   |            395 |           396 |            3 |
| n!                    |          3 | church   |            646 |           688 |           15 |
| n!                    |          3 | binary   |           3472 |          3851 |           19 |
| n!                    |          5 | church   |              - |             - |          243 |
| n!                    |          5 | binary   |              - |             - |           39 |
| n!                    |          7 | church   |              - |             - |        10083 |
| n!                    |          7 | binary   |              - |             - |           69 |
| n!                    |         20 | binary   |              - |             - |          314 |
| [n n n n] · [n n n n] |         15 | church   |            270 |          1181 |         1803 |
| [n n n n] · [n n n n] |         15 | binary   |           2880 |          4708 |           54 |
| [n n n n] · [n n n n] |        255 | church   |              - |             - |       520203 |
| [n n n n] · [n n n n] |        255 | binary   |              - |             - |           94 |
| [n n n n] · [n n n n] |       4095 | binary   |              - |             - |          134 |
| [n n n n] · [n n n n] | 2147483647 | binary   |              - |             - |          324 |
