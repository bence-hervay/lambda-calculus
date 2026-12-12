The reversal model on the tokens 3 1 2 0, with the hard rule:

| part | what it computes | beta-steps | share |
|------|------------------|-----------:|------:|
| embedding | a lookup in the trie of rows a token, plus the positional row | 1089 | 3.9 % |
| queries | a matrix of weights applied to every position | 3524 | 12.6 % |
| keys | a matrix of weights applied to every position | 3564 | 12.8 % |
| values | a matrix of weights applied to the positions selected | 3620 | 13.0 % |
| scores | every query times every key, exactly | 1318 | 4.7 % |
| selection | the rule on every position's row of scores | 462 | 1.7 % |
| head output | the output projection of what every position receives | 2325 | 8.3 % |
| attention sum | what the head adds, added to the sequence | 584 | 2.1 % |
| hidden layer | a matrix of weights and a bias on every position | 4075 | 14.6 % |
| rectifier | the positive part of the hidden layer | 235 | 0.8 % |
| output layer | a matrix of weights and a bias on every position | 2745 | 9.8 % |
| feed-forward sum | the output added to the sequence | 824 | 3.0 % |
| unembedding | a logit a token at every position, and their argmax | 3420 | 12.3 % |
| plumbing | taking the weights apart, the fold over the blocks | 92 | 0.3 % |
| total | | 27877 | 100 % |

A model of one block of width 8 with dense random weights of 4 bits (seed 1) at scale 4, on the tokens 0 to 7, with the hard rule:

| part | what it computes | beta-steps | share |
|------|------------------|-----------:|------:|
| embedding | a lookup in the trie of rows a token, plus the positional row | 5935 | 0.7 % |
| queries | a matrix of weights applied to every position | 100966 | 11.5 % |
| keys | a matrix of weights applied to every position | 97689 | 11.1 % |
| values | a matrix of weights applied to the positions selected | 52975 | 6.0 % |
| scores | every query times every key, exactly | 121032 | 13.8 % |
| selection | the rule on every position's row of scores | 6107 | 0.7 % |
| head output | the output projection of what every position receives | 116709 | 13.3 % |
| attention sum | what the head adds, added to the sequence | 5487 | 0.6 % |
| hidden layer | a matrix of weights and a bias on every position | 137566 | 15.6 % |
| rectifier | the positive part of the hidden layer | 891 | 0.1 % |
| output layer | a matrix of weights and a bias on every position | 82804 | 9.4 % |
| feed-forward sum | the output added to the sequence | 7335 | 0.8 % |
| unembedding | a logit a token at every position, and their argmax | 144514 | 16.4 % |
| plumbing | taking the weights apart, the fold over the blocks | 112 | 0.0 % |
| total | | 880122 | 100 % |
