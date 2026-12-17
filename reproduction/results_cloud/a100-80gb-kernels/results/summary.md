| experiment                                    | setting           | paper (A10)   | ours (A100 80GB PCIe)   | ours, fixed kernel   |   ideal ours |   paper (3090) |   paper (A100) |
|:----------------------------------------------|:------------------|:--------------|:------------------------|:---------------------|-------------:|---------------:|---------------:|
| Fig.1 peak 72k×18k                            | batch 1           | 3.87          | 3.77                    | 3.77                 |         3.92 |                |                |
| Fig.1 peak 72k×18k                            | batch 2           | 3.87          | 3.75                    | 3.75                 |         3.9  |                |                |
| Fig.1 peak 72k×18k                            | batch 4           | 3.87          | 3.77                    | 3.77                 |         3.92 |                |                |
| Fig.1 peak 72k×18k                            | batch 8           | 3.89          | 3.76                    | 3.75                 |         3.91 |                |                |
| Fig.1 peak 72k×18k                            | batch 16          | 3.89          | 3.77                    | 3.81                 |         3.89 |                |                |
| Fig.1 peak 72k×18k                            | batch 32          | 3.82          | 3.29                    | 3.26                 |         3.91 |                |                |
| Fig.1 peak 72k×18k                            | batch 64          | 3.09          | 2.07                    | 2.06                 |         2.3  |                |                |
| Fig.1 peak 72k×18k                            | batch 128         | 1.55          | 1.25                    | 1.27                 |         1.35 |                |                |
| Fig.9 layer shapes, batch 16                  | Llama7B           | 3.69          | 2.97                    |                      |              |           3.6  |           2.22 |
| Fig.9 layer shapes, batch 16                  | Llama13B          | 3.79          | 3.43                    |                      |              |           3.69 |           2.8  |
| Fig.9 layer shapes, batch 16                  | Llama33B          | 3.83          | 3.5                     |                      |              |           4.14 |           3.04 |
| Fig.9 layer shapes, batch 16                  | Llama65B          | 3.85          | 3.57                    |                      |              |           4.05 |           3.2  |
| Fig.9 layer shapes, batch 16                  | Falcon180B        | 3.74          | 3.64                    |                      |              |           4.26 |           3.64 |
| Fig.10 sustained 72k×18k                      | batch 1           | 3.86          | 3.7                     |                      |         3.99 |                |                |
| Fig.10 sustained 72k×18k                      | batch 2           | 3.88          | 10.16                   |                      |        11    |                |                |
| Fig.10 sustained 72k×18k                      | batch 4           | 3.89          | 11.15                   |                      |        12.05 |                |                |
| Fig.10 sustained 72k×18k                      | batch 8           | 3.91          | 11.24                   |                      |        12.14 |                |                |
| Fig.10 sustained 72k×18k                      | batch 16          | 3.93          | 11.92                   |                      |        12.02 |                |                |
| Fig.10 sustained 72k×18k                      | batch 32          | 3.27          | 11.33                   |                      |        12.12 |                |                |
| Fig.10 sustained 72k×18k                      | batch 64          | 1.71          | 6.69                    |                      |         6.69 |                |                |
| Fig.10 sustained 72k×18k                      | batch 128         | 1.0           | 3.01                    |                      |         2.98 |                |                |
| Correctness, Llama-7B shapes, g128 (16 cases) | cases within 1e-3 | not reported  | 15/16                   | 16/16                |              |                |                |