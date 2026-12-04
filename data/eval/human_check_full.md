Whole pipeline against the human labeller: 50 requirement checks (balanced by the system's answer).

| Measure | Value |
|---|---|
| Overall agreement | 62% (31/50) [48%, 74%] |
| "Supported" is right | 60% (12/20) [39%, 78%] |
| Real skills found | 92% (12/13) [67%, 99%] |
| "Not found" is right | 95% (19/20) [76%, 99%] |
| Real gaps found | 58% (19/33) [41%, 73%] |
| Cohen's kappa | 0.38 |

Confusion matrix (rows = human, columns = system; Supported, Partially supported, Not found):
  Supported            [12, 1, 0]
  Partially supported  [3, 0, 1]
  Not found            [5, 9, 19]
