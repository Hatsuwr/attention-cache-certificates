module

public import P13Cache.Quadratic
public import Mathlib.Data.Finset.Max
public import Mathlib.Algebra.Order.BigOperators.Group.Finset
public import Mathlib.Algebra.BigOperators.Ring.Finset
public import Mathlib.Data.Fintype.Basic

@[expose] public section

namespace Cache

variable {ι : Type*} [Fintype ι]

/-- A supporting line found by maximizing the slope on the positive side. -/
theorem slope (d f : ι → ℝ) (pos : ∃ i, 0 < d i)
    (pair : ∀ i j, ∀ t : ℝ, 0 ≤ t → t ≤ 1 →
      t * d i + (1-t)*d j = 0 → t*f i + (1-t)*f j ≤ 0) :
    ∃ s : ℝ, ∀ i, f i ≤ s * d i := by
  classical
  let S := Finset.univ.filter (fun i => 0 < d i)
  have hn : S.Nonempty := by
    obtain ⟨i,hi⟩ := pos
    exact ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i,hi⟩⟩
  obtain ⟨j,hj,hmax⟩ := Finset.exists_max_image S (fun i => f i / d i) hn
  have hd : 0 < d j := (Finset.mem_filter.mp hj).2
  refine ⟨f j / d j,fun i => ?_⟩
  by_cases h : 0 < d i
  · exact (div_le_iff₀ h).mp (hmax i (Finset.mem_filter.mpr ⟨Finset.mem_univ i,h⟩))
  have hp : 0 < d j - d i := by linarith
  have hh := pair i j (d j/(d j-d i)) (by positivity)
    (by rw [div_le_iff₀ hp]; linarith) (by field_simp;ring)
  field_simp at hh
  rw [div_mul_eq_mul_div, le_div_iff₀ hd]
  linarith

/-- A mass and one moment equality reduce a linear bound to two rows.
No compactness, division by row masses, or full-support hypothesis is required. -/
theorem two_rows (d f p : ι → ℝ) (hp : ∀ i, 0 ≤ p i)
    (moment : ∑ i, p i * d i = 0)
    (pair : ∀ i j, ∀ t : ℝ, 0 ≤ t → t ≤ 1 →
      t * d i + (1-t)*d j = 0 → t*f i + (1-t)*f j ≤ 0) :
    ∑ i, p i * f i ≤ 0 := by
  have line : ∃ s : ℝ, ∀ i, f i ≤ s * d i := by
    by_cases h : ∃ i, 0 < d i
    · exact slope d f h pair
    by_cases h' : ∃ i, 0 < - d i
    · obtain ⟨s,hs⟩ := slope (fun i => -d i) f h' (by
        intro i j t ht ht' h0
        apply pair i j t ht ht'
        linarith)
      exact ⟨-s, fun i => by simpa using hs i⟩
    push Not at h h'
    refine ⟨0,fun i => ?_⟩
    have dz : d i = 0 := by linarith [h i,h' i]
    simpa using pair i i 1 (by norm_num) le_rfl (by simp [dz])
  obtain ⟨s,hs⟩ := line
  calc
    _ ≤ ∑ i, s * (p i * d i) := Finset.sum_le_sum (fun i _ => by
      rw [mul_left_comm s]
      exact mul_le_mul_of_nonneg_left (hs i) (hp i))
    _ = 0 := by rw [← Finset.mul_sum, moment, mul_zero]

end Cache
