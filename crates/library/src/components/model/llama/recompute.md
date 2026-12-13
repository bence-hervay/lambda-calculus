At the sizes of stories260K (width 64, hidden 172, 5 blocks of 8 heads on 4 key-value heads, 512 tokens), one application of each part, on weights of nine bits drawn as the model's are and activations as its normalisations leave them, on a machine that collects whenever its heap has doubled from 64 objects:

| part | applications | beta-steps | instructions | peak survivors |
|------|-------------:|-----------:|-------------:|---------------:|
| embed, a row of 64 of 512 | 1 a position | 2570 | 6667 | 482 |
| normalise 64 | 10 a position | 106132 | 227315 | 13120 |
| query 64 × 64 | 5 a position | 1039119 | 2200550 | 29401 |
| key, value 32 × 64 | 10 a position | 530700 | 1123427 | 28788 |
| key, value cut into 4 heads | 10 a position | 540 | 2113 | 81 |
| query cut into 8 heads | 5 a position | 1720 | 5621 | 83 |
| heads joined, 8 of 8 | 5 a position | 609 | 6717 | 271 |
| output 64 × 64 | 5 a position | 926112 | 1958981 | 23784 |
| residual 64 | 10 a position | 7955 | 19209 | 1273 |
| gate, up 172 × 64 | 10 a position | 2712124 | 5744707 | 31529 |
| gated 172 | 5 a position | 504725 | 1064866 | 44921 |
| down 64 × 172 | 5 a position | 2244131 | 4743480 | 62820 |
| final normalise 64 | 1 for the scores read | 107706 | 230488 | 14521 |
| classifier 512 × 64 | 1 for the scores read | 7738309 | 16386251 | 35915 |
| rotate query 64, at position 1 | 5 a position | 17887 | 40539 | 578 |
| rotate query 64, at position 16 | 5 a position | 88050 | 189869 | 1245 |
| rotate query 64, at position 64 | 5 a position | 95044 | 204629 | 1264 |
| rotate query 64, at position 256 | 5 a position | 99484 | 214304 | 1425 |
| rotate key 32, at position 1 | 5 a position | 8967 | 20403 | 350 |
| rotate key 32, at position 16 | 5 a position | 43383 | 93638 | 726 |
| rotate key 32, at position 64 | 5 a position | 46886 | 101083 | 753 |
| rotate key 32, at position 256 | 5 a position | 49135 | 105843 | 775 |
| attend, a head of 8, at position 1 | 40 a position | 13695 | 29489 | 2204 |
| attend, a head of 8, at position 16 | 40 a position | 91783 | 195002 | 6075 |
| attend, a head of 8, at position 64 | 40 a position | 278176 | 590283 | 14325 |
| attend, a head of 8, at position 256 | 40 a position | 973261 | 2064757 | 44659 |

A step with the cache, and the same position recomputed from the whole text:

| position | beta-steps, cached | instructions, cached | peak survivors, cached | beta-steps, recomputed | instructions, recomputed | peak survivors, recomputed | recomputed over cached |
|---------:|------:|------:|------:|------:|------:|------:|------:|
| 1 | 65687245 | 139176461 | 62820 | 65687245 | 139176461 | 62820 | 1.0 |
| 16 | 69333660 | 146909806 | 62820 | ≈ 962477015 | ≈ 2039439051 | 62820 | ≈ 13.9 |
| 64 | 76841865 | 162832071 | 62820 | ≈ 4097835065 | ≈ 8683601842 | 62820 | ≈ 53.3 |
| 256 | 104678710 | 221883206 | 62820 | ≈ 20031293930 | ≈ 42455380181 | 62820 | ≈ 191.4 |

At the sizes of SmolLM2-135M (width 576, hidden 1536, 30 blocks of 9 heads on 3 key-value heads, 49152 tokens), one application of each part, on weights of nine bits drawn as the model's are and activations as its normalisations leave them, on a machine that collects whenever its heap has doubled from 64 objects:

| part | applications | beta-steps | instructions | peak survivors |
|------|-------------:|-----------:|-------------:|---------------:|
| embed, a row of 576 of 49152 | 1 a position | 245770 | 545447 | 47784 |
| normalise 576 | 60 a position | 893590 | 1912769 | 117372 |
| query 576 × 576 | 30 a position | 70432416, scaled from 6847596 on 56 of its 576 rows | 148954361, scaled from 14481674 | at least 246351, on 56 rows |
| key, value 192 × 576 | 60 a position | 23499905, scaled from 6854139 on 56 of its 192 rows | 49703509, scaled from 14496857 | at least 247245, on 56 rows |
| key, value cut into 3 heads | 60 a position | 2529 | 8759 | 386 |
| query cut into 9 heads | 30 a position | 16227 | 45435 | 494 |
| heads joined, 9 of 64 | 30 a position | 5176 | 38560 | 1307 |
| output 576 × 576 | 30 a position | 63576318, scaled from 6181031 on 56 of its 576 rows | 134304305, scaled from 13057363 | at least 205211, on 56 rows |
| residual 576 | 60 a position | 72422 | 173876 | 11086 |
| gate, up 1536 × 576 | 60 a position | 188433517, scaled from 6869972 on 56 of its 1536 rows | 398558016, scaled from 14530761 | at least 249441, on 56 rows |
| gated 1536 | 30 a position | 1547121 | 3298548 | 89903 |
| down 576 × 1536 | 30 a position | 180111716, scaled from 6566573 on 21 of its 576 rows | 380343058, scaled from 13866674 | at least 551825, on 21 rows |
| final normalise 576 | 1 for the scores read | 757909 | 1626909 | 111596 |
| classifier 49152 × 576 | 1 for the scores read | 5977217609, scaled from 6809981 on 56 of its 49152 rows | 12641226459, scaled from 14402439 | at least 246094, on 56 rows |
| rotate query 576, at position 1 | 30 a position | 159761 | 359001 | 3767 |
| rotate query 576, at position 16 | 30 a position | 701634 | 1512325 | 8285 |
| rotate query 576, at position 64 | 30 a position | 777012 | 1673485 | 8999 |
| rotate query 576, at position 256 | 30 a position | 805617 | 1735052 | 9615 |
| rotate key 192, at position 1 | 30 a position | 53441 | 120429 | 1385 |
| rotate key 192, at position 16 | 30 a position | 230294 | 496798 | 2909 |
| rotate key 192, at position 64 | 30 a position | 255452 | 550573 | 3115 |
| rotate key 192, at position 256 | 30 a position | 265524 | 572199 | 3342 |
| attend, a head of 64, at position 1 | 270 a position | 81073 | 175147 | 14489 |
| attend, a head of 64, at position 16 | 270 a position | 416556 | 887452 | 25178 |
| attend, a head of 64, at position 64 | 270 a position | 1115187 | 2374038 | 27121 |
| attend, a head of 64, at position 256 | 270 a position | 4175126 | 8884299 | 35486 |

A step with the cache, and the same position recomputed from the whole text (every figure includes the scaled parts above):

| position | beta-steps, cached | instructions, cached | peak survivors, cached | beta-steps, recomputed | instructions, recomputed | peak survivors, recomputed | recomputed over cached |
|---------:|------:|------:|------:|------:|------:|------:|------:|
| 1 | 28251294058 | 59736015155 | at least 551825 | 28251294058 | 59736015155 | at least 551825 | 1.0 |
| 16 | 28363436248 | 59974228295 | at least 551825 | ≈ 363248209678 | ≈ 768039147080 | at least 551825 | ≈ 12.8 |
| 64 | 28555082698 | 60382054565 | at least 551825 | ≈ 1442445663328 | ≈ 3049936887866 | at least 551825 | ≈ 50.5 |
| 256 | 29382426538 | 62142320825 | at least 551825 | ≈ 5857088922748 | ≈ 12385729212230 | at least 551825 | ≈ 199.3 |
