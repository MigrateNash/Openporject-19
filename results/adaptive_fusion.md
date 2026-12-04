# Adaptive RRF by query category

| Category | Validation n | Best w_lex | Best k | Validation MRR | Test n | Test MRR | Test Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| api | 710 | 0.4 | 5 | 0.5046 | 780 | 0.4877 | 0.7218 |
| short | 9723 | 0.5 | 5 | 0.3862 | 9814 | 0.3864 | 0.6313 |
| medium | 8925 | 0.5 | 5 | 0.4686 | 9149 | 0.4720 | 0.7148 |
| long | 96 | 0.6 | 5 | 0.5826 | 42 | 0.6239 | 0.9048 |

Overall test: MRR 0.4304, Recall 0.6741
Fixed 0.5/0.5 k=10: MRR 0.4260, Recall 0.6772
