| part | what it computes | beta-steps | share |
|------|------------------|-----------:|------:|
| embedding | a lookup in the trie of rows a token, plus the positional row | 1089 | 3.0 % |
| queries | a matrix of weights applied to every position | 4970 | 13.6 % |
| keys | a matrix of weights applied to every position | 5010 | 13.7 % |
| values | a matrix of weights applied to the positions selected | 5642 | 15.5 % |
| scores | every query times every key, exactly | 1836 | 5.0 % |
| selection | the rule on every position's row of scores | 463 | 1.3 % |
| attention sum | the selections added to the sequence | 584 | 1.6 % |
| hidden layer | a matrix of weights and a bias on every position | 5652 | 15.5 % |
| rectifier | the positive part of the hidden layer | 235 | 0.6 % |
| output layer | a matrix of weights and a bias on every position | 3263 | 8.9 % |
| feed-forward sum | the output added to the sequence | 810 | 2.2 % |
| unembedding | a logit a token at every position, and their argmax | 6891 | 18.9 % |
| plumbing | taking the weights apart, the fold over the blocks | 56 | 0.2 % |
| total | | 36501 | 100 % |
