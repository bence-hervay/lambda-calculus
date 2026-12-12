| part | what it computes | beta-steps | share |
|------|------------------|-----------:|------:|
| embedding | a lookup in the trie of rows a token, plus the positional row | 1089 | 4.0 % |
| queries | a matrix of weights applied to every position | 4891 | 18.0 % |
| keys | a matrix of weights applied to every position | 4927 | 18.1 % |
| values | a matrix of weights applied to the positions selected | 5499 | 20.2 % |
| scores | every query times every key, exactly | 1771 | 6.5 % |
| selection | the rule on every position's row of scores | 476 | 1.8 % |
| attention sum | the selections added to the sequence | 584 | 2.1 % |
| hidden layer | a matrix of weights and a bias on every position | 203 | 0.7 % |
| rectifier | the positive part of the hidden layer | 63 | 0.2 % |
| output layer | a matrix of weights and a bias on every position | 2092 | 7.7 % |
| feed-forward sum | the output added to the sequence | 817 | 3.0 % |
| unembedding | a logit a token at every position, and their argmax | 4723 | 17.4 % |
| plumbing | taking the weights apart, the fold over the blocks | 56 | 0.2 % |
| total | | 27191 | 100 % |
