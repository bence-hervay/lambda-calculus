At the sizes of stories260K (width 64, hidden 172, 5 blocks of 8 heads on 4 key-value heads, 512 tokens), one application of each part, on weights of nine bits drawn as the model's are and activations as its normalisations leave them, on a machine that collects whenever its heap has doubled from 64 objects:

| part | applications | beta-steps | instructions | peak survivors |
|------|-------------:|-----------:|-------------:|---------------:|
| normalise 64 | 10 a position | 106132 | 227315 | 13120 |
| query 64 × 64 | 5 a position | 1038994 | 2200292 | 29578 |
| key, value 32 × 64 | 10 a position | 530639 | 1123297 | 28771 |
| output 64 × 64 | 5 a position | 925987 | 1958723 | 23781 |
| residual 64 | 10 a position | 7955 | 19209 | 1273 |
| gate, up 172 × 64 | 10 a position | 2711783 | 5744017 | 31567 |
| gated 172 | 5 a position | 504725 | 1064866 | 44921 |
| down 64 × 172 | 5 a position | 2244006 | 4743222 | 62904 |
| final normalise 64 | 1 for the scores read | 107706 | 230488 | 14521 |
| classifier 512 × 64 | 1 for the scores read | 7737288 | 16384201 | 35953 |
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
| 1 | 65660714 | 139072854 | 62904 | 65660714 | 139072854 | 62904 | 1.0 |
| 16 | 69307129 | 146806199 | 62904 | ≈ 962067834 | ≈ 2037812089 | 62904 | ≈ 13.9 |
| 64 | 76815334 | 162728464 | 62904 | ≈ 4096201404 | ≈ 8677100144 | 62904 | ≈ 53.3 |
| 256 | 104652179 | 221779599 | 62904 | ≈ 20024762349 | ≈ 42429379539 | 62904 | ≈ 191.3 |

At the sizes of SmolLM2-135M (width 576, hidden 1536, 30 blocks of 9 heads on 3 key-value heads, 49152 tokens), one application of each part, on weights of nine bits drawn as the model's are and activations as its normalisations leave them, on a machine that collects whenever its heap has doubled from 64 objects:

| part | applications | beta-steps | instructions | peak survivors |
|------|-------------:|-----------:|-------------:|---------------:|
| normalise 576 | 60 a position | 893590 | 1912769 | 117372 |
| query 576 × 576 | 30 a position | 70431294, scaled from 6847487 on 56 of its 576 rows | 148952036, scaled from 14481448 | at least 246594, on 56 rows |
| key, value 192 × 576 | 60 a position | 23499531, scaled from 6854030 on 56 of its 192 rows | 49702734, scaled from 14496631 | at least 247558, on 56 rows |
| output 576 × 576 | 30 a position | 63575197, scaled from 6180922 on 56 of its 576 rows | 134301980, scaled from 13057137 | at least 206951, on 56 rows |
| residual 576 | 60 a position | 72422 | 173876 | 11086 |
| gate, up 1536 × 576 | 60 a position | 188430528, scaled from 6869863 on 56 of its 1536 rows | 398551817, scaled from 14530535 | at least 249466, on 56 rows |
| gated 1536 | 30 a position | 1547121 | 3298548 | 89903 |
| down 576 × 1536 | 30 a position | 180110646, scaled from 6566534 on 21 of its 576 rows | 380340699, scaled from 13866588 | at least 554057, on 21 rows |
| final normalise 576 | 1 for the scores read | 757909 | 1626909 | 111596 |
| classifier 49152 × 576 | 1 for the scores read | 5977121938, scaled from 6809872 on 56 of its 49152 rows | 12641028096, scaled from 14402213 | at least 245912, on 56 rows |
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
| 1 | 28249857617 | 59731597245 | at least 554057 | 28249857617 | 59731597245 | at least 554057 | 1.0 |
| 16 | 28361999807 | 59969810385 | at least 554057 | ≈ 363226661687 | ≈ 767971435965 | at least 554057 | ≈ 12.8 |
| 64 | 28553646257 | 60377636655 | at least 554057 | ≈ 1442359758377 | ≈ 3049666638495 | at least 554057 | ≈ 50.5 |
| 256 | 29380990097 | 62137902915 | at least 554057 | ≈ 5856745589957 | ≈ 12384648809835 | at least 554057 | ≈ 199.3 |
