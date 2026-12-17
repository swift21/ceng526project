| experiment                                    | setting           | paper (A10)   | ours (L4)   | ours, fixed kernel   |   ideal ours |   paper (3090) |   paper (A100) |
|:----------------------------------------------|:------------------|:--------------|:------------|:---------------------|-------------:|---------------:|---------------:|
| Fig.1 peak 72k×18k                            | batch 1           | 3.87          | 3.87        | 3.87                 |         3.88 |                |                |
| Fig.1 peak 72k×18k                            | batch 2           | 3.87          | 3.89        | 3.89                 |         3.9  |                |                |
| Fig.1 peak 72k×18k                            | batch 4           | 3.87          | 3.86        | 3.87                 |         3.88 |                |                |
| Fig.1 peak 72k×18k                            | batch 8           | 3.89          | 3.86        | 3.86                 |         3.88 |                |                |
| Fig.1 peak 72k×18k                            | batch 16          | 3.89          | 3.85        | 3.85                 |         3.87 |                |                |
| Fig.1 peak 72k×18k                            | batch 32          | 3.82          | 3.84        | 3.84                 |         3.92 |                |                |
| Fig.1 peak 72k×18k                            | batch 64          | 3.09          | 3.8         | 3.77                 |         3.49 |                |                |
| Fig.1 peak 72k×18k                            | batch 128         | 1.55          | 2.03        | 1.99                 |         1.72 |                |                |
| Fig.9 layer shapes, batch 16                  | Llama7B           | 3.69          | 3.92        |                      |              |           3.6  |           2.22 |
| Fig.9 layer shapes, batch 16                  | Llama13B          | 3.79          | 3.75        |                      |              |           3.69 |           2.8  |
| Fig.9 layer shapes, batch 16                  | Llama33B          | 3.83          | 3.79        |                      |              |           4.14 |           3.04 |
| Fig.9 layer shapes, batch 16                  | Llama65B          | 3.85          | 3.77        |                      |              |           4.05 |           3.2  |
| Fig.9 layer shapes, batch 16                  | Falcon180B        | 3.74          | 3.96        |                      |              |           4.26 |           3.64 |
| Fig.10 sustained 72k×18k                      | batch 1           | 3.86          | 3.54        |                      |         3.88 |                |                |
| Fig.10 sustained 72k×18k                      | batch 2           | 3.88          | 3.87        |                      |         3.88 |                |                |
| Fig.10 sustained 72k×18k                      | batch 4           | 3.89          | 3.87        |                      |         3.88 |                |                |
| Fig.10 sustained 72k×18k                      | batch 8           | 3.91          | 3.87        |                      |         3.88 |                |                |
| Fig.10 sustained 72k×18k                      | batch 16          | 3.93          | 3.85        |                      |         3.88 |                |                |
| Fig.10 sustained 72k×18k                      | batch 32          | 3.27          | 3.87        |                      |         3.92 |                |                |
| Fig.10 sustained 72k×18k                      | batch 64          | 1.71          | 4.02        |                      |         3.2  |                |                |
| Fig.10 sustained 72k×18k                      | batch 128         | 1.0           | 2.1         |                      |         1.59 |                |                |
| Correctness, Llama-7B shapes, g128 (16 cases) | cases within 1e-3 | not reported  | 12/16       | 16/16                |              |                |                |