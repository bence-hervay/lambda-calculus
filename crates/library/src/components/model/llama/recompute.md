At the sizes of stories260K (width 64, hidden 172, 5 blocks of 8 heads on 4 key-value heads, 512 tokens), one application of each part, on weights of nine bits drawn as the model's are and activations as its normalisations leave them, on a machine that collects whenever its heap has doubled from 64 objects:

| part | applications | beta-steps | instructions | peak survivors |
|------|-------------:|-----------:|-------------:|---------------:|
| embed, a row of 64 of 512 | 1 a position | 2570 | 6667 | 482 |
| normalise 64 | 10 a position | 106132 | 227315 | 13120 |
| query 64 × 64 | 5 a position | 1058569 | 2225877 | 322949 |
| key, value 32 × 64 | 10 a position | 639014 | 1341747 | 225161 |
| key, value cut into 4 heads | 10 a position | 540 | 2113 | 81 |
| query cut into 8 heads | 5 a position | 1720 | 5621 | 83 |
| heads joined, 8 of 8 | 5 a position | 609 | 6717 | 271 |
| output 64 × 64 | 5 a position | 935543 | 1965715 | 280047 |
| residual 64 | 10 a position | 7955 | 19209 | 1273 |
| gate, up 172 × 64 | 10 a position | 2246751 | 4735247 | 381887 |
| gated 172 | 5 a position | 504725 | 1064866 | 44921 |
| down 64 × 172 | 5 a position | 2284974 | 4794706 | 711609 |
| final normalise 64 | 1 for the scores read | 107706 | 230488 | 14521 |
| classifier 512 × 64 | 1 for the scores read | 5640829 | 11902032 | 371625 |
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
| 1 | 60367795 | 127197277 | 711609 | 60367795 | 127197277 | 711609 | 1.0 |
| 16 | 64014210 | 134930622 | 711609 | ≈ 908828015 | ≈ 1915035392 | 711609 | ≈ 14.2 |
| 64 | 71522415 | 150852887 | 711609 | ≈ 3889531505 | ≈ 8199439863 | 711609 | ≈ 54.4 |
| 256 | 99359260 | 209904022 | 711609 | ≈ 19204372130 | ≈ 40532184922 | 711609 | ≈ 193.3 |

At the sizes of SmolLM2-135M (width 576, hidden 1536, 30 blocks of 9 heads on 3 key-value heads, 49152 tokens), one application of each part, on weights of nine bits drawn as the model's are and activations as its normalisations leave them, on a machine that collects whenever its heap has doubled from 64 objects:

| part | applications | beta-steps | instructions | peak survivors |
|------|-------------:|-----------:|-------------:|---------------:|
| embed, a row of 576 of 49152 | 1 a position | 245770 | 545447 | 47784 |
| normalise 576 | 60 a position | 893590 | 1912769 | 117372 |
| query 576 × 576 | 30 a position | 60390793, scaled from 7437225 on 56 of its 576 rows | 126855143, scaled from 15600809 | at least 2546845, on 56 rows |
| key, value 192 × 576 | 60 a position | 21312892, scaled from 7450738 on 56 of its 192 rows | 44756157, scaled from 15629635 | at least 2583325, on 56 rows |
| key, value cut into 3 heads | 60 a position | 2529 | 8759 | 386 |
| query cut into 9 heads | 30 a position | 16227 | 45435 | 494 |
| heads joined, 9 of 64 | 30 a position | 5176 | 38560 | 1307 |
| output 576 × 576 | 30 a position | 53936162, scaled from 6598872 on 56 of its 576 rows | 113177739, scaled from 13832854 | at least 2296877, on 56 rows |
| residual 576 | 60 a position | 72422 | 173876 | 11086 |
| gate, up 1536 × 576 | 60 a position | 159663385, scaled from 7466423 on 56 of its 1536 rows | 335462272, scaled from 15663450 | at least 2612599, on 56 rows |
| gated 1536 | 30 a position | 1547121 | 3298548 | 89903 |
| down 576 × 1536 | 30 a position | 190985908, scaled from 8758369 on 21 of its 576 rows | 400039303, scaled from 18341131 | at least 3811944, on 21 rows |
| final normalise 576 | 1 for the scores read | 757909 | 1626909 | 111596 |
| classifier 49152 × 576 | 1 for the scores read | 4960321399, scaled from 7402947 on 56 of its 49152 rows | 10421496352, scaled from 15529015 | at least 2598824, on 56 rows |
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
| 1 | 25112741538 | 52727813118 | at least 3811944 | 25112741538 | 52727813118 | at least 3811944 | 1.0 |
| 16 | 25224883728 | 52966026258 | at least 3811944 | ≈ 328284812508 | ≈ 689203866093 | at least 3811944 | ≈ 13.0 |
| 64 | 25416530178 | 53373852528 | at least 3811944 | ≈ 1305642763278 | ≈ 2741254954239 | at least 3811944 | ≈ 51.4 |
| 256 | 26243874018 | 55134118788 | at least 3811944 | ≈ 5312928011178 | ≈ 11157660668043 | at least 3811944 | ≈ 202.4 |
