# Block certificates for attention caches

With Python 3.12, run both programs using the standard library. Keep assertions enabled.

    python -I -B -S run.py

[Recorded results](results.txt) include the rational counterexample in [mixed-budget-check.py](mixed-budget-check.py). This example shows why separate safe allocations need a joint test. The workload and device replays have separate instructions.

## [mixed-budgets.py](mixed-budgets.py)

Check the 9/8 bound’s cubic comparison through order 64 and its squared polynomial identity. The universal statements use written proofs.
