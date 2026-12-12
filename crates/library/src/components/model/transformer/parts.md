The reversal model on the tokens 3 1 2 0, with the hard rule:

| part | what it computes | beta-steps | share |
|------|------------------|-----------:|------:|
| embedding | a lookup in the trie of rows a token, plus the positional row | 1089 | 4.6 % |
| queries | a matrix of weights applied to every position | 2751 | 11.5 % |
| keys | a matrix of weights applied to every position | 2791 | 11.7 % |
| values | a matrix of weights applied to the positions selected | 2847 | 11.9 % |
| scores | every query times every key, exactly | 1201 | 5.0 % |
| selection | the rule on every position's row of scores | 462 | 1.9 % |
| head output | the output projection of what every position receives | 2274 | 9.5 % |
| attention sum | what the head adds, added to the sequence | 584 | 2.4 % |
| hidden layer | a matrix of weights and a bias on every position | 3302 | 13.9 % |
| rectifier | the positive part of the hidden layer | 235 | 1.0 % |
| output layer | a matrix of weights and a bias on every position | 2694 | 11.3 % |
| feed-forward sum | the output added to the sequence | 843 | 3.5 % |
| unembedding | a logit a token at every position, and their argmax | 2672 | 11.2 % |
| plumbing | taking the weights apart, the fold over the blocks | 93 | 0.4 % |
| total | | 23838 | 100 % |

A model of one block of width 8 with dense random weights of 4 bits (seed 1) at scale 4, on the tokens 0 to 7, with the hard rule:

| part | what it computes | beta-steps | share |
|------|------------------|-----------:|------:|
| embedding | a lookup in the trie of rows a token, plus the positional row | 5935 | 1.0 % |
| queries | a matrix of weights applied to every position | 66793 | 11.0 % |
| keys | a matrix of weights applied to every position | 65790 | 10.8 % |
| values | a matrix of weights applied to the positions selected | 35390 | 5.8 % |
| scores | every query times every key, exactly | 92015 | 15.1 % |
| selection | the rule on every position's row of scores | 6107 | 1.0 % |
| head output | the output projection of what every position receives | 75800 | 12.5 % |
| attention sum | what the head adds, added to the sequence | 5487 | 0.9 % |
| hidden layer | a matrix of weights and a bias on every position | 87503 | 14.4 % |
| rectifier | the positive part of the hidden layer | 891 | 0.1 % |
| output layer | a matrix of weights and a bias on every position | 66873 | 11.0 % |
| feed-forward sum | the output added to the sequence | 7350 | 1.2 % |
| unembedding | a logit a token at every position, and their argmax | 91674 | 15.1 % |
| plumbing | taking the weights apart, the fold over the blocks | 113 | 0.0 % |
| total | | 607721 | 100 % |

The same model generating with the cache of keys and values, its last step after the tokens 0 to 6: the token it chooses read at the last position, the keys and the values of the seven before it kept, with the hard rule. Every product of weights is the accumulator's, made for the one vector it meets, and the scores are its dot products, the query made a multiplier once.

| part | what it computes | beta-steps | share |
|------|------------------|-----------:|------:|
| embedding | a lookup in the trie of rows, plus the positional row | 814 | 0.9 % |
| key | a matrix of weights applied to the new position | 10185 | 10.9 % |
| value | a matrix of weights applied to the new position | 10222 | 10.9 % |
| push | the key and the value appended to the cache, evaluated | 834 | 0.9 % |
| query | a matrix of weights applied to the new position | 10238 | 10.9 % |
| scores | the query times every key kept, exactly | 11840 | 12.6 % |
| selection | the rule on the scores and the values kept | 756 | 0.8 % |
| head output | the output projection of what the position receives | 10635 | 11.4 % |
| attention sum | what the head adds, rounded and added to the position | 1167 | 1.2 % |
| hidden layer | a matrix of weights and a bias on the position | 12312 | 13.2 % |
| rectifier | the positive part of the hidden layer | 104 | 0.1 % |
| output layer | a matrix of weights and a bias on the position | 9246 | 9.9 % |
| feed-forward sum | the output added to the position | 936 | 1.0 % |
| unembedding | a logit a token, and their argmax | 14007 | 15.0 % |
| plumbing | taking the weights and the caches apart, the loop, the forcing | 327 | 0.3 % |
| total | | 93623 | 100 % |
