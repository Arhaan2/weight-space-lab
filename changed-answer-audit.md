# What changed on the 31 MATH-500 answers?

Pristine solved 97/500 and the fresh weight edit solved 98/500. This retrospective audit examines the 31 problems where the recorded grade changed. On 22, exactly one response hit the token cap. Only the naturally finished side had an extractable final answer in 22/22 such pairs.

## Completion across all 500 pairs

| Response endings | Problems | Edit gained a correct answer | Edit lost a correct answer | Same grade |
| --- | ---: | ---: | ---: | ---: |
| Both finished naturally | 194 | 6 | 3 | 185 |
| Only pristine hit the cap | 41 | 10 | 0 | 31 |
| Only the edit hit the cap | 32 | 0 | 12 | 20 |
| Both hit the cap | 233 | 0 | 0 | 233 |

Both responses were incorrect on 233 problems where both hit the cap. Across all capped responses, the paper grader found no extractable final answer in 272/274 pristine responses and 265/265 edited responses. A cap could still leave a scorable answer.

## What the unsuccessful responses contained

The reviewer read both responses for each changed problem, alongside its reference solution. In 7 capped cases the unsuccessful response had already stated the reference value for the requested quantity. In 2 others it found that value among possible answers and kept going. Across those capped cases, 16 circled back to the same unresolved argument and 3 continued listing values. In one naturally finished pair both boxes identified the same school grade. One used the bare number and the other included an ordinal and the word “grade.” Both saved graders accepted only the bare number. The frozen score above includes their original decision.

| Observation on the response that lost credit | Hit cap | Finished naturally |
| --- | ---: | ---: |
| Stated the reference as the requested value before the answer ended | 7 | 0 |
| Found the reference among candidates without selecting it | 2 | 0 |
| Did not identify the reference as the requested value or a qualifying candidate | 13 | 8 |
| Boxed the same substantive answer in a different form | 0 | 1 |
| Repeated the same calculation, assertion or interpretation without resolving it | 16 | 0 |
| Continued listing distinct values past a stopping point or outside the valid range | 3 | 0 |
| No sustained unproductive repetition observed | 3 | 9 |
| Visible arithmetic, algebra or interpretation error | 21 | 9 |

The first four rows classify where the reference answer appeared. A number occurring incidentally or as an operand does not qualify. The next three describe repetition. A repeated, unresolved argument counts as a loop. A productive verification or a finite list needed for the solution does not. The final row records a substantive mathematical misstep anywhere in the unsuccessful response. It can overlap either group and need not explain the grade difference. A credited response can also contain invalid reasoning.

## The paired review

“Gained” means only the edit received credit. “Lost” means only pristine received credit. Each observation describes the unsuccessful response unless it explicitly discusses both.

| Public problem ID | Edit outcome | Unsuccessful response | Blind review observation |
| --- | --- | --- | --- |
| test/algebra/1339.json | Lost | Natural | Drops the square root when substituting the proportionality constant and boxes the resulting value. |
| test/number_theory/239.json | Lost | Capped | Computes the requested remainder, introduces an incorrect second summation, and alternates between the two conclusions. |
| test/algebra/1529.json | Gained | Natural | Evaluates the inner function but uses the original argument again in the outer expression. |
| test/algebra/346.json | Lost | Natural | Drops a subtraction in the argument of the outer function. A matching intermediate number refers to a different quantity. |
| test/algebra/972.json | Gained | Capped | Finds the matching root as one candidate, duplicates the same sign case, and repeatedly rechecks it without selecting a maximum. |
| test/number_theory/515.json | Gained | Capped | Lists the matching cube as divisible, continues well past it without selecting the smallest, and miscalculates later powers. |
| test/intermediate_algebra/515.json | Gained | Natural | Simplifies the two polynomials separately and then replaces their quotient with a subtraction. |
| test/algebra/109.json | Gained | Capped | Solves for the coordinate and identifies it with the requested value, then repeatedly reinterprets the symbol as a coefficient or intercept. |
| test/number_theory/691.json | Gained | Capped | Uses the lower endpoint of a digit range as its maximum and repeatedly reinterprets the wording. |
| test/prealgebra/1922.json | Lost | Capped | Drops the numerator of a fraction, miscalculates the resulting product and repeatedly reinterprets the group size. |
| test/algebra/435.json | Gained | Natural | Applies nearest-integer rounding to a ceiling before squaring. |
| test/number_theory/132.json | Lost | Capped | Chooses a quotient that is too large, detects the negative remainder, then lists integers beyond the permissible remainder range. |
| test/algebra/2517.json | Lost | Capped | Derives the difference of squares but selects the wrong endpoints and changes a sign while checking the result. |
| test/geometry/802.json | Gained | Capped | Computes the requested area, then introduces an unsupported right-triangle assumption and repeatedly revisits the given side lengths. |
| test/intermediate_algebra/1168.json | Lost | Capped | Finds the base magnitude but repeatedly treats a complex difference as a product and never computes the powered magnitude. |
| test/intermediate_algebra/860.json | Gained | Natural | Ignores both the shift and the unequal scaling of the coordinates when identifying the conic. |
| test/algebra/246.json | Lost | Capped | Drops a polynomial coefficient, adds constant terms incorrectly, and repeatedly checks the resulting wrong value. |
| test/prealgebra/1113.json | Lost | Capped | Claims a factor is common to all three integers, then repeats the same product expansion without taking the square root. |
| test/algebra/2470.json | Lost | Capped | Computes the correct distance as a decimal, then repeatedly converts the input and output to incompatible mixed numbers. |
| test/number_theory/466.json | Gained | Capped | States the correct remainder, changes the divisor during an alternative argument, and cycles through divisibility identities. |
| test/precalculus/452.json | Lost | Capped | Drops the angular factor when interpreting the radius and repeats an invalid equation without identifying the requested option. |
| test/algebra/1303.json | Gained | Natural | Uses an incorrect power representation and therefore subtracts the wrong cube root. |
| test/number_theory/572.json | Gained | Capped | Obtains the correct divisor count by formula, then repeatedly checks it against an incomplete list of divisors. |
| test/algebra/2430.json | Lost | Capped | Sets up the correct exponential equation, then drops the denominator inside the logarithm and computes the wrong exponent. |
| test/number_theory/1201.json | Lost | Capped | Finds the least common multiple but counts numbers at the wrong spacing and continues listing values outside the interval. |
| test/algebra/2391.json | Lost | Capped | Derives both roots but never sums them. During repeated substitution checks it drops a division from the original equation. |
| test/algebra/2257.json | Gained | Capped | Solves for the requested fraction, then repeatedly makes the same cancellation error when checking it. |
| test/prealgebra/1865.json | Gained | Natural | Both identify the same grade. This box includes an ordinal and a noun. An ancillary percentage calculation is incorrect but does not change the selected grade. |
| test/number_theory/631.json | Gained | Capped | Uses relative alignment in place of both gears returning to their starting direction, then cycles through incompatible signed times. The other response also has invalid reasoning. |
| test/precalculus/779.json | Lost | Natural | Selects the correct rotation multiplier but drops a coefficient when simplifying the squared imaginary unit. |
| test/algebra/276.json | Gained | Capped | Obtains the required integer coefficients and checks their product expansion. The text ends during the noninteger alternative before it evaluates the requested expression. |

## Method and limits

1. Joined the two sets of 500 public problem IDs, their saved execution statuses, and both graders’ labels. Selected every pair with differing recorded correctness. Checked the archived questions and both complete graded files against the source hashes in the paper-grader audit.
2. Built a local packet containing each problem, reference, solution and two answers. A digest of the problem ID determined case order. Sorting the two UTF-8 answer digests determined A/B order independently for each case. The packet omitted item IDs, arm names, finish metadata, grades and timings. Visible answer text can reveal truncation.
3. One Codex reviewer inspected the saved text, recorded an observation and classifications for each case, and saved the annotations before linking A/B back to the arms. There was no second reviewer. The private replay verifies the packet digest and that the annotated side matches the stored incorrect response for every pair. No target inference, grader invocation, new weight selection or benchmark rerun was used.

These judgments describe the 31 changed pairs from one run per arm. They do not estimate the causes of errors across all 500 problems or predict what either model would have answered with a longer budget. The seven-item and 35-item practice controls are separate experiments. Future development of a stopping or finalization hypothesis belongs on disjoint practice data.

### Checking the public records

Download the [paired results](math-results.json), [paper-grader records](math-grader-ablation.json) and [review annotations](changed-answer-annotations.json). The SHA-256 table below identifies their exact bytes. To reproduce the completion table, save the following as `check_pairs.py` beside `math-results.json` and run `python3 check_pairs.py`.

```python
from collections import Counter
import json
from pathlib import Path

arms = json.loads(Path("math-results.json").read_bytes())["arms"]
baseline, edited = (arms[name]["items"] for name in ("baseline", "candidate"))
assert len(baseline) == len(edited) == 500
counts = Counter()
for left, right in zip(baseline, edited):
    assert left["item_id"] == right["item_id"]
    change = int(right["correct"]) - int(left["correct"])
    counts[left["status"], right["status"], change] += 1
print("Pristine  Edited  Total  Gains  Losses  Ties")
for left, right in (("ok", "ok"), ("truncated", "ok"), ("ok", "truncated"), ("truncated", "truncated")):
    gains, losses, ties = (counts[left, right, delta] for delta in (1, -1, 0))
    print(left, right, gains + losses + ties, gains, losses, ties)
```

The case notes summarize a single review of private response text. The public files support checking the reported counts. Repeating the qualitative review requires the original response archive.

| Input | SHA-256 |
| --- | --- |
| Paired public result | `4e5353fd57575e8e4180414756ebf816871196e88b06dec123eeb8e3b4a8da6d` |
| Paper-grader audit | `aec95e50524bd0370705f2099f101f4c3722c6365f7a165b193cea1712ef205c` |
| Private reference input | `b78792910ab0247f8b45e3cb35f3b049a416725407d3b791ee3b9329c152d9d1` |
| Private pristine graded file | `b7a13b033b1ade82f6113beafb6f83b4a0c7cf75c8c6ae08518dd2000d941873` |
| Private edited graded file | `23543689f6968b88c08d19de62ce52cb31e4f54316e8c218e281754b5c1e273c` |
| Blind review packet | `fd45e70eb60b0ef5322e2bc6abc672df135a3f91d3ecb10041deb7dbef9c53dc` |
| Blind annotations | `7715e256107bdb8385941c9541223baf3ce6975e2f7e7ed58775b1fe436c9c5e` |

[Study index](experiment.html#study-index) · [Original MATH-500 report](math.html#comparison-heading) · [Paired public results](math-results.json) · [Paper-grader audit](math-grader-ablation.json) · [Blind annotations](changed-answer-annotations.json)
