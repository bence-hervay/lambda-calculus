The reversal model on the tokens 3 1 2 0, with the hard rule:

| part | what it computes | beta-steps | share |
|------|------------------|-----------:|------:|
| embedding | a lookup in the trie of rows a token, plus the positional row | 1089 | 4.2 % |
| queries | a matrix of weights applied to every position | 3524 | 13.4 % |
| keys | a matrix of weights applied to every position | 3564 | 13.6 % |
| values | a matrix of weights applied to the positions selected | 4196 | 16.0 % |
| scores | every query times every key, exactly | 1318 | 5.0 % |
| selection | the rule on every position's row of scores | 463 | 1.8 % |
| attention sum | the selections added to the sequence | 584 | 2.2 % |
| hidden layer | a matrix of weights and a bias on every position | 4206 | 16.0 % |
| rectifier | the positive part of the hidden layer | 235 | 0.9 % |
| output layer | a matrix of weights and a bias on every position | 2745 | 10.5 % |
| feed-forward sum | the output added to the sequence | 824 | 3.1 % |
| unembedding | a logit a token at every position, and their argmax | 3420 | 13.0 % |
| plumbing | taking the weights apart, the fold over the blocks | 57 | 0.2 % |
| total | | 26225 | 100 % |

A model of one block of width 8 with dense random weights of 4 bits (seed 1) at scale 4, on the tokens 0 to 7, with the hard rule:

| part | what it computes | beta-steps | share |
|------|------------------|-----------:|------:|
| embedding | a lookup in the trie of rows a token, plus the positional row | 7003 | 0.9 % |
| queries | a matrix of weights applied to every position | 107136 | 13.7 % |
| keys | a matrix of weights applied to every position | 108858 | 13.9 % |
| values | a matrix of weights applied to the positions selected | 73672 | 9.4 % |
| scores | every query times every key, exactly | 115392 | 14.8 % |
| selection | the rule on every position's row of scores | 5334 | 0.7 % |
| attention sum | the selections added to the sequence | 5706 | 0.7 % |
| hidden layer | a matrix of weights and a bias on every position | 132580 | 17.0 % |
| rectifier | the positive part of the hidden layer | 891 | 0.1 % |
| output layer | a matrix of weights and a bias on every position | 83110 | 10.6 % |
| feed-forward sum | the output added to the sequence | 7406 | 0.9 % |
| unembedding | a logit a token at every position, and their argmax | 134392 | 17.2 % |
| plumbing | taking the weights apart, the fold over the blocks | 57 | 0.0 % |
| total | | 781537 | 100 % |
