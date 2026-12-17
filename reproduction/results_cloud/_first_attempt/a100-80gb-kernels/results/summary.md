| experiment                                    | setting           | paper (A10)   | ours (A100-SXM4-80GB)   | ours, fixed kernel   |   ideal ours |   paper (3090) |   paper (A100) |
|:----------------------------------------------|:------------------|:--------------|:------------------------|:---------------------|-------------:|---------------:|---------------:|
| Fig.1 peak 72k×18k                            | batch 1           | 3.87          | 3.78                    | 3.78                 |         3.88 |                |                |
| Fig.1 peak 72k×18k                            | batch 2           | 3.87          | 3.77                    | 3.77                 |         3.87 |                |                |
| Fig.1 peak 72k×18k                            | batch 4           | 3.87          | 3.8                     | 3.8                  |         3.9  |                |                |
| Fig.1 peak 72k×18k                            | batch 8           | 3.89          | 3.77                    | 3.78                 |         3.88 |                |                |
| Fig.1 peak 72k×18k                            | batch 16          | 3.89          | 3.82                    | 3.82                 |         3.87 |                |                |
| Fig.1 peak 72k×18k                            | batch 32          | 3.82          | 3.34                    | 3.37                 |         3.88 |                |                |
| Fig.1 peak 72k×18k                            | batch 64          | 3.09          | 2.05                    | 2.09                 |         2.33 |                |                |
| Fig.1 peak 72k×18k                            | batch 128         | 1.55          | 1.12                    | 1.15                 |         1.26 |                |                |
| Fig.9 layer shapes, batch 16                  | Llama7B           | 3.69          | 2.99                    |                      |              |           3.6  |           2.22 |
| Fig.9 layer shapes, batch 16                  | Llama13B          | 3.79          | 3.6                     |                      |              |           3.69 |           2.8  |
| Fig.9 layer shapes, batch 16                  | Llama33B          | 3.83          | 3.65                    |                      |              |           4.14 |           3.04 |
| Fig.9 layer shapes, batch 16                  | Llama65B          | 3.85          | 3.64                    |                      |              |           4.05 |           3.2  |
| Fig.9 layer shapes, batch 16                  | Falcon180B        | 3.74          | 3.69                    |                      |              |           4.26 |           3.64 |
| Fig.10 sustained 72k×18k                      | batch 1           | 3.86          | 3.79                    |                      |         3.88 |                |                |
| Fig.10 sustained 72k×18k                      | batch 2           | 3.88          | 5.81                    |                      |         6.45 |                |                |
| Fig.10 sustained 72k×18k                      | batch 4           | 3.89          | 5.79                    |                      |         5.95 |                |                |
| Fig.10 sustained 72k×18k                      | batch 8           | 3.91          | 4.05                    |                      |         4.55 |                |                |
| Fig.10 sustained 72k×18k                      | batch 16          | 3.93          | 13.05                   |                      |        13.09 |                |                |
| Fig.10 sustained 72k×18k                      | batch 32          | 3.27          | 5.97                    |                      |         7.37 |                |                |
| Fig.10 sustained 72k×18k                      | batch 64          | 1.71          | 4.51                    |                      |         4.96 |                |                |
| Fig.10 sustained 72k×18k                      | batch 128         | 1.0           | 1.68                    |                      |         1.84 |                |                |
| Correctness, Llama-7B shapes, g128 (16 cases) | cases within 1e-3 | not reported  | 14/16                   | 16/16                |              |                |                |