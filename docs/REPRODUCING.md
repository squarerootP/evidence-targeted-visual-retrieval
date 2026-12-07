# Reproducing the archived results

Run the four commands in the root README. The CPU replay uses pinned upstream
annotations and the archived score arrays, rankings, settings, and timing records.
It checks the six archived follow-up studies and writes reports to
`validation-output/`. The timing check recomputes the recorded statistics.

The worker sources show the original Colab experiments. Re-running image encoding
requires upstream photographs, weights, and locally built caches. Archived cosine
arrays let readers inspect ranking and fusion without downloading these inputs.
