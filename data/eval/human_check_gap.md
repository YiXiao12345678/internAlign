Gap analysis against the human labeller: 50 requirement checks, the same 50 the human labelled.

| Measure | Earlier (GPT-4o-mini) | Current (gpt-5-mini) |
|---|---|---|
| Overall agreement | 88% (44/50) [76%, 94%] | 80% (40/50) [67%, 89%] |
| "Supported" is right | 90% (26/29) [74%, 96%] | 81% (29/36) [65%, 90%] |
| Real skills found | 90% (26/29) [74%, 96%] | 100% (29/29) [88%, 100%] |
| "Not found" is right | 100% (17/17) [82%, 100%] | 100% (11/11) [74%, 100%] |
| Real gaps found | 85% (17/20) [64%, 95%] | 55% (11/20) [34%, 74%] |
| Cohen's kappa | 0.77 | 0.59 |

Confusion matrix of the current model (rows = human, columns = system; Supported, Partially supported, Not found):
  Supported            [29, 0, 0]
  Partially supported  [1, 0, 0]
  Not found            [6, 3, 11]

Quotes removed by the code guard: 0
