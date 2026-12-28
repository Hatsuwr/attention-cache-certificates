module

public import P13Cache.Softmax

/- Statements of the selected declarations, followed by their axiom reports. -/
set_option pp.maxSteps 1000000
set_option pp.deepTerms true
set_option pp.proofs true
#check Cache.cone_iff
#check Cache.unit_iff
#check Cache.test_iff
#check Cache.slope
#check Cache.two_rows
#check Cache.pair_iff
#check Cache.signed_iff_zero
#check Cache.signed_bound
#check Cache.exact_signed
#check Cache.test_mono
#check Cache.ordered_pairs
#check Cache.uniform_signed
#check Cache.uniform_absolute
#check Cache.weight_pos
#check Cache.simplex
#check Cache.realize
#check Cache.change_measure
#check Cache.radial
#check Cache.signed_pair_test

#print axioms Cache.cone_iff
#print axioms Cache.unit_iff
#print axioms Cache.test_iff
#print axioms Cache.slope
#print axioms Cache.two_rows
#print axioms Cache.pair_iff
#print axioms Cache.signed_iff_zero
#print axioms Cache.signed_bound
#print axioms Cache.exact_signed
#print axioms Cache.test_mono
#print axioms Cache.ordered_pairs
#print axioms Cache.uniform_signed
#print axioms Cache.uniform_absolute
#print axioms Cache.weight_pos
#print axioms Cache.simplex
#print axioms Cache.realize
#print axioms Cache.change_measure
#print axioms Cache.radial
#print axioms Cache.signed_pair_test
