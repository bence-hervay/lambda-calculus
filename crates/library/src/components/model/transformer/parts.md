| part | what it computes | beta-steps | share |
|------|------------------|-----------:|------:|
| embedding | a lookup in the trie of rows a token, plus the positional row | 1089 | 3.7 % |
| queries | a matrix of weights applied to every position | 4970 | 16.7 % |
| keys | a matrix of weights applied to every position | 5010 | 16.8 % |
| values | a matrix of weights applied to the positions selected | 5642 | 18.9 % |
| scores | every query times every key, exactly | 1836 | 6.2 % |
| selection | the rule on every position's row of scores | 470 | 1.6 % |
| attention sum | the selections added to the sequence | 584 | 2.0 % |
| hidden layer | a matrix of weights and a bias on every position | 209 | 0.7 % |
| rectifier | the positive part of the hidden layer | 63 | 0.2 % |
| output layer | a matrix of weights and a bias on every position | 2193 | 7.4 % |
| feed-forward sum | the output added to the sequence | 803 | 2.7 % |
| unembedding | a logit a token at every position, and their argmax | 6891 | 23.1 % |
| plumbing | taking the weights apart, the fold over the blocks | 56 | 0.2 % |
| total | | 29816 | 100 % |
