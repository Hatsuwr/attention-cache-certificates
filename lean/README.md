# The signed pair test for a finite attention bank

The main result is [Cache.signed_pair_test](P13Cache/Softmax.lean), the exact criterion of Proposition 5 in normalized coordinates.

## Statement

Take a finite index type, two families of keys in a real inner product space, two families of scalar values, a nonnegative query radius and a real tolerance. The original and decoded evaluations use the same nonempty mask and the same finite real bias per row. In each evaluation, a row receives weight proportional to the exponential of its query score plus its bias.

The absolute difference between the two outputs is at most the tolerance for **every** query in the ball, mask and bias vector if and only if both signed tests pass on all ordered pairs. Ordering uses the original values. Negating both value families gives the opposite sign, equivalent to complementing them after normalization. Repeated indices include singleton tests. Decoded values may lie outside the source interval. The factor is the exponential of the radius times the norm of the difference of key errors.

## Proof route

* [Quadratic](P13Cache/Quadratic.lean) proves the exact quadratic test on the unit interval by homogenization. It includes the zero endpoint cases.
* [Support](P13Cache/Support.lean) proves the two-row reduction by a supporting line. On the positive side of the centered moment, choose the maximum ratio of the objective to that moment. The two-row inequalities extend its line to every row. Reversing the moment covers the opposite case.
* [Bank](P13Cache/Bank.lean) proves the fixed-tilt equivalence on the simplex. In the reverse direction a measure supported on the chosen two indices retrieves the pair inequality.
* [Uniform](P13Cache/Uniform.lean) proves monotonicity and the equivalence for a family of tilts whose pairwise upper bounds are attained. Each pair may have a different maximizing query.
* [Softmax](P13Cache/Softmax.lean) constructs any desired probability vector using its support as a mask and finite log biases. It proves the change of measure between the two softmax outputs and realizes each worst tilt by a radial query, including coincident key errors and radius zero.

This proves the criterion in exact real arithmetic. It gives no floating-point guarantee. The clipping and causal sections, the heterogeneous mixing envelope with its 9/8 bound, device measurements and implementation are outside this proof.

## Reproduction

The project contains 6 Lean files including the entry file and supporting modules. [The entry file](CacheCheck.lean) prints the types and axiom reports for 19 named declarations. These include intermediate lemmas. Several declarations can contribute to one manuscript theorem.

The [toolchain](lean-toolchain) pins Lean 4.37.1 (`6be762c4573d467cf3159beda61a8e74cc269a36`). The [manifest](lake-manifest.json) pins Mathlib at `58f6e1abecd1dd1ec62c854c5c1d0aa266502bcf` and records all other dependency revisions. Run the commands from this directory with Lean and Lake available.

    lake exe cache get CacheCheck.lean
    lake build
    lake env lean -s65536 CacheCheck.lean

Compare the final output with [statements.txt](statements.txt), which lists the types followed by their axiom reports. [AXIOMS.txt](AXIOMS.txt) gives a shorter, dependency-only view. The listed declarations depend only on `propext`, `Classical.choice` and `Quot.sound`, or a subset. [SHA256SUMS.txt](SHA256SUMS.txt) lists the distributed files in this directory except the inventory itself.

For a separate kernel replay after the build, use the following command. The prefixes cover the project libraries and the entry module.

    lake env leanchecker -v P13Cache CacheCheck

## Source and credit

Codex wrote the Lean proof and checked it with the pinned compiler. A separate agent compared the formal statement with the manuscript.

Original Lean code and configuration use the [MIT license](LICENSE-MIT). Dependencies retain their own licenses.
