module

public import P13Cache.Support

@[expose] public section

namespace Cache

/-- An ordered pair with true-to-decoded tilt factors u and w.
The formula uses unnormalized numerators. -/
theorem pair_iff (v l x z u w τ : ℝ) (hu : 0 < u) (hw : 0 < w) :
    Test (l-z) (v-l) (x-z) (u/w) τ ↔
    ∀ t : ℝ, 0 ≤ t → t ≤ 1 →
      t*(u*(v-(t*x+(1-t)*z)-τ)) + (1-t)*(w*(l-(t*x+(1-t)*z)-τ)) ≤ 0 := by
  rw [test_iff _ _ _ _ _ (div_pos hu hw)]
  refine forall_congr' fun t => forall_congr' fun h0 => forall_congr' fun h1 => ?_
  have H : 0 < 1+(u/w-1)*t := by
    rcases h0.eq_or_lt with he|hp
    · rw [← he];norm_num
    · nlinarith [mul_pos (div_pos hu hw) hp]
  rw [sub_le_iff_le_add, add_comm (l-z), ← le_sub_iff_add_le, div_le_iff₀ H]
  field_simp
  constructor <;> intro h <;> linarith

variable {ι : Type*} [Fintype ι]

noncomputable def err (v x u p : ι → ℝ) : ℝ :=
  (∑ i, p i * (u i * v i)) / (∑ i, p i * u i) - ∑ i, p i * x i

theorem signed_iff_zero (v x u p : ι → ℝ) (τ : ℝ) (hu : ∀ i, 0 < u i)
    (hp : ∀ i, 0 ≤ p i) (one : ∑ i, p i = 1) :
    err v x u p ≤ τ ↔
      ∑ i, p i * (u i * (v i - (∑ k, p k * x k) - τ)) ≤ 0 := by
  have hd : 0 < ∑ i, p i * u i := by
    obtain ⟨j, hj⟩ : ∃ j, 0 < p j := by
      by_contra! h
      have hz := Finset.sum_nonpos (s:=Finset.univ) (fun i _ => h i)
      linarith
    exact Finset.sum_pos' (fun i _ => mul_nonneg (hp i) (hu i).le)
      ⟨j,Finset.mem_univ _,mul_pos hj (hu j)⟩
  unfold err
  rw [sub_le_iff_le_add, div_le_iff₀ hd]
  simp only [mul_sub, Finset.sum_sub_distrib, ← mul_assoc, ← Finset.sum_mul]
  constructor <;> intro h <;> linarith


def Pairs (v x u : ι → ℝ) (τ : ℝ) : Prop :=
  ∀ i j, Test (v j - x j) (v i - v j) (x i - x j) (u i/u j) τ

theorem signed_bound (v x u p : ι → ℝ) (τ : ℝ) (hu : ∀ i, 0 < u i)
    (hp : ∀ i, 0 ≤ p i) (one : ∑ i, p i = 1) (pairs : Pairs v x u τ) :
    err v x u p ≤ τ := by
  rw [signed_iff_zero v x u p τ hu hp one]
  let m := ∑ k, p k * x k
  apply two_rows (fun i => x i - m) (fun i => u i * (v i - m - τ)) p hp
  · simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, one, one_mul, m, sub_self]
  · intro i j t h0 h1 ht
    have e : m = t * x i + (1-t)*x j := by linarith
    rw [e]
    exact (pair_iff _ _ _ _ _ _ _ (hu i) (hu j)).mp (pairs i j) t h0 h1

theorem exact_signed (v x u : ι → ℝ) (τ : ℝ) (hu : ∀ i, 0 < u i) :
    Pairs v x u τ ↔ ∀ p : ι → ℝ, (∀ i, 0 ≤ p i) → ∑ i, p i = 1 → err v x u p ≤ τ := by
  classical
  refine ⟨fun h p hp one => signed_bound v x u p τ hu hp one h, ?_⟩
  intro h i j
  apply (pair_iff _ _ _ _ _ _ _ (hu i) (hu j)).mpr
  intro t h0 h1
  let p := fun k => (if k = i then t else 0) + (if k = j then 1-t else 0)
  have eval (f : ι → ℝ) : ∑ k, p k * f k = t * f i + (1-t) * f j := by
    simp [p, add_mul, ite_mul, Finset.sum_add_distrib]
  have hp : ∀ k, 0 ≤ p k := by
    intro k
    unfold p
    split_ifs <;> linarith
  have one : ∑ k, p k = 1 := by simpa using eval (fun _ => 1)
  have he := (signed_iff_zero v x u p τ hu hp one).mp (h p hp one)
  rw [eval x,eval] at he
  exact he

end Cache
