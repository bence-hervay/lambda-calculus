The programs of the imperative language on natural numbers, in steps natively, and as terms in beta-steps and in objects kept:

| program | steps | beta-steps, lazy | beta-steps, strict | memory, lazy | memory, strict |
|---------|------:|-----:|-----:|-----:|-----:|
| factorial of 20 | 62 | 19136 | 23767 | 367 | 526 |
| gcd of 832040 and 514229 | 113 | 15896 | 20807 | 356 | 377 |
| Collatz steps of 27 | 446 | 17061 | 27442 | 1792 | 199 |
| Collatz steps of 27, by division | 446 | 113040 | 123421 | 2971 | 331 |
| sum of squares to 1000 | 3003 | 837629 | 1025260 | 36983 | 353 |
| primes below 100 | 1052 | 152459 | 162970 | 848 | 363 |
| primes below 1000, by the sieve | 7728 | 1257720 | 1530453 | 103916 | 15347 |

The programs of the imperative language on integers, in steps natively, and as terms in beta-steps and in objects kept:

| program | steps | beta-steps, lazy | beta-steps, strict | memory, lazy | memory, strict |
|---------|------:|-----:|-----:|-----:|-----:|
| factorial of 20 | 62 | 19579 | 24446 | 366 | 538 |
| gcd of 832040 and 514229 | 113 | 16479 | 21874 | 354 | 363 |
| Collatz steps of 27 | 446 | 22190 | 33899 | 2046 | 212 |
| Collatz steps of 27, by division | 446 | 119971 | 131680 | 3191 | 330 |
| sum of squares to 1000 | 3003 | 881628 | 1081261 | 36993 | 361 |
| primes below 100 | 1052 | 167079 | 179890 | 934 | 362 |
| primes below 1000, by the sieve | 7728 | 1323435 | 1621082 | 104992 | 15503 |

The programs of the machines, natively in instructions carried out, and as terms in beta-steps, with the beta-steps an instruction after them, and in objects kept:

| program | instructions | threaded | listed | memory, threaded | memory, listed |
|---------|-------------:|-----:|-----:|-----:|-----:|
| counter: add 300 to 0 | 602 | 11721 (19.5) | 19550 (32.5) | 2507 | 3054 |
| counter: multiply 30 by 30 | 4592 | 124565 (27.1) | 222282 (48.4) | 12577 | 14687 |
| stack: count down from 3000 | 21003 | 307496 (14.6) | 631570 (30.1) | 138 | 141 |
| stack: the factorial of 20 | 225 | 10322 (45.9) | 14067 (62.5) | 566 | 618 |
