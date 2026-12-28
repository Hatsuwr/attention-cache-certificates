# Error certificates for kernel summaries and quantized attention caches

David LaPierre · December 2026 · v1.0.0 · 19 pages

[Paper](paper/v1/main.pdf) · [LaTeX](paper/v1/main.tex) · [Checks](checks/README.md) · [Lean](lean/README.md) · [Single-call measurements](experiments/single-call/README.md) · [Device study](experiments/device/README.md) · [Release](https://github.com/Hatsuwr/attention-cache-certificates/releases/tag/v1.0.0) · [Series](https://github.com/Hatsuwr/approximation-and-recovery)

Section 2 treats clipped kernel summaries and a causal dictionary. Proposition 5 gives an exact signed test on a full query ball with arbitrary shared finite biases and all nonempty masks. Proposition 6 proves the sharp 9/8 factor for the mixing relaxation. In the device study the packed frozen payload was about 18.7% smaller than FP16. Including the FP32 recovery copy raised storage to about 2.81 times FP16. The study demonstrated no speedup.

## Reproduce the checks

From the repository root, use Python 3.12 with the [dependencies listed here](checks/README.md).

    python -I -B -S verify.py
    python -B checks/run.py

The first command checks the file inventory. The second runs examples and arithmetic tests with assertions enabled. See the [recorded output](checks/results.txt) and [verification limits](VERIFICATION_STATUS.md).

The storage panel starting one quarter through each book is shared with the query study. See the two protocols for data and hardware requirements. Neither replay runs the value-selection algorithms.

## Lean verification

Lean verifies the signed pair criterion of Proposition 5, including necessity for free shared biases. The sharp mixing bound has a written proof. The experiments test particular formats and the displacement guard. See the [statement guide](lean/README.md) and the [printed types and axiom reports](lean/statements.txt). To run the automated proof checks, follow the [rebuild instructions](VERIFICATION_STATUS.md#rebuild-the-proofs).

## Related papers

- [Sharp dimension bounds for continuous and linear softmax attention sketches](https://github.com/Hatsuwr/softmax-query-dimension/releases/tag/v1.0.0)
- [Choosing decoded values for softmax attention](https://github.com/Hatsuwr/softmax-value-selection/releases/tag/v1.0.0)

## Citation and credit

Cite the [versioned manuscript](https://github.com/Hatsuwr/attention-cache-certificates/releases/tag/v1.0.0) using [CITATION.cff](CITATION.cff). See [contributions and AI assistance](PROVENANCE.md) and [licensing](LICENSE_SCOPE.md). The paper is offered under CC BY 4.0. Original code is MIT licensed. Third-party rights are unchanged.
