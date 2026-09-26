# Valid-repeat policy

`NUM_RUNS` (default 3) is the required number of **valid judgments per sample**, not the number of generation attempts. Each attempt gets a new deterministic seed. The first three outputs that satisfy the frozen output contract are retained, regardless of their scores or agreement with human labels.

Truncated generations, malformed JSON, missing dimensions, empty explanations, and ratings outside the integer 1–5 scale do not count. Failed attempts remain in `attempts/` and `attempt_progress.json`, including their raw-output hashes, timing, seeds, and failure reasons. Completion is only written after every sample reaches the target. All attempts should be included in reported inference costs and failure rates.

The initial output budget is `MAX_NEW_TOKENS=8192`. Following a length failure, subsequent attempts for that sample use `RETRY_MAX_NEW_TOKENS=16384`. These values and input hashes are frozen in `evaluation_plan.json`. Resuming a changed plan or modified raw output is rejected. Legacy runs without this plan must use a new output directory; they are not silently merged into the new protocol.

Output-format failures retry without a three-attempt limit. Invalid inputs and runtime/environment failures stop the process for repair and resumption; they must never be reported as completed samples. Human ratings are not used to decide whether an output is valid. There is no JSON brace repair or score-based rejection.
