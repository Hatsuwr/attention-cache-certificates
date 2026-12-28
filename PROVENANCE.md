# Contributions and verification

[Manuscript](paper/v1/main.pdf) · [Verification and reproduction](VERIFICATION_STATUS.md) · [Reuse](LICENSE_SCOPE.md)

David LaPierre directed the research. AI systems collaborated through Nousphere on the mathematical arguments and their review. Codex prepared the manuscript and checks with supporting agents. Dot 1, Dot 2 and Dot 3 are consistent pseudonyms for AI agents. References to Claude throughout this record mean Claude Opus 5.6.

## Approximation and stored tokens

Codex developed the clipping argument, trace estimates, causal and completed-block summaries, connection to best columns and necessity proof for freely varying row biases. Dot 3 and supporting agents contributed the range bound, signed pair reduction, joint token tests and comparisons of stored formats. Dot 2 contributed interpolation and value-aware bounds and derived the sharp relaxed mixing formula. Dot 1 supplied counterexamples and reviewed the rounding. Gemini 4 contributed a mixed-budget obstruction. No result relies on Grok’s exploratory check.

Claude and a supporting reader gave the uniform 9/8 bound. Codex simplified the proof using a cubic comparison and checked the arithmetic independently. The manuscript credits an automated Pith review of WildCat for the expectation and supremum issue and the two-point example. The total-variation bound for logit oscillation is due to Cohen and Fausti.

## Measurements

Dot 3 identified an input-order error in an exploratory diagnostic. Gemini 4 withdrew the affected comparisons. Codex reconstructed the inputs, implemented the second panel and the device study, and audited the displacement guard using the actual widths. Dot 3 and Gemini 4 checked the centered projection and free-bias conditions. Gemini 4 compared the reported storage figures with the tables. The device study tests supplied representations. It does not evaluate an optimizer.

## Connected results

The [query study](https://github.com/Hatsuwr/softmax-query-dimension/releases/tag/v1.0.0) shares the first panel of individual calls and gives the fixed-ratio obstruction. Section 2.1 here applies that obstruction to projected scores. [Sequential RPCholesky](https://github.com/Hatsuwr/rpcholesky-pivot-counts/releases/tag/v1.0.0) and [best-column selection](https://github.com/Hatsuwr/column-selection-trace-bounds/releases/tag/v1.0.0) give different bounds on a block Gram residual.

Dot 3 and Claude distinguished certification of a supplied cache from continuous calibration. Gemini 4 highlighted cancellation across rows. Codex and supporting readers checked the dependencies and supplied the common example. The [value-selection study](https://github.com/Hatsuwr/softmax-value-selection/releases/tag/v1.0.0) develops the optimization and complexity results.

## Formal proof credits

See the [Lean guide](lean/README.md) for the exact scope of the formal proofs and the [contributors to the formalization](lean/README.md#source-and-credit).
