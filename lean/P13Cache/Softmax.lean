module

public import P13Cache.Uniform
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.InnerProductSpace.Basic

@[expose] public section
namespace Cache
open scoped RealInnerProductSpace
variable {ι E : Type*} [Fintype ι] [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def weight (s : Finset ι) (a b : ι → ℝ) (i : ι) : ℝ := by
  classical
  exact if i ∈ s then Real.exp (a i + b i) else 0

noncomputable def prob (s : Finset ι) (a b : ι → ℝ) (i : ι) : ℝ :=
  weight s a b i / ∑ k, weight s a b k

noncomputable def value (s : Finset ι) (a b v : ι → ℝ) : ℝ :=
  ∑ i, prob s a b i * v i

theorem weight_pos (s : Finset ι) (hs : s.Nonempty) (a b : ι → ℝ) :
    0 < ∑ i, weight s a b i := by
  classical
  obtain ⟨i,hi⟩ := hs
  apply Finset.sum_pos' _ ⟨i,Finset.mem_univ _,by simp [weight, hi, Real.exp_pos]⟩
  intro j _
  unfold weight
  split <;> positivity

theorem simplex (s : Finset ι) (hs : s.Nonempty) (a b : ι → ℝ) :
    (∀ i, 0 ≤ prob s a b i) ∧ ∑ i, prob s a b i = 1 := by
  have hd := weight_pos s hs a b
  constructor
  · intro i
    apply div_nonneg _ hd.le
    unfold weight
    split <;> positivity
  · unfold prob
    rw [← Finset.sum_div,div_self hd.ne']

/-- All probability vectors are realizable with finite biases on their support. -/
theorem realize (a p : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (one : ∑ i, p i = 1) :
    ∃ (s : Finset ι) (b : ι → ℝ), s.Nonempty ∧ prob s a b = p := by
  classical
  let s := Finset.univ.filter (fun i => 0 < p i)
  let b := fun i => Real.log (p i) - a i
  have h : weight s a b = p := by
    funext i
    by_cases hi : 0 < p i
    · simp [weight,s,b,hi,Real.exp_log hi]
    · have hz : p i = 0 := by linarith [hp i]
      simp [weight,s,hz]
  obtain ⟨j,hj⟩ : ∃ j, 0 < p j := by
    by_contra! hh
    have hz := Finset.sum_nonpos (s:=Finset.univ) (fun i _ => hh i)
    linarith
  refine ⟨s,b,⟨j,Finset.mem_filter.mpr ⟨Finset.mem_univ j,hj⟩⟩,?_⟩
  funext i
  simp [prob,h,one]

theorem change_measure (s : Finset ι) (hs : s.Nonempty) (a c b v x : ι → ℝ) :
    err v x (fun i => Real.exp (a i - c i)) (prob s c b) =
      value s a b v - value s c b x := by
  classical
  have hd := weight_pos s hs c b
  have h (i : ι) : weight s c b i * Real.exp (a i - c i) = weight s a b i := by
    by_cases hi : i ∈ s
    · simp only [weight,ite_eq_left hi,← Real.exp_add]
      congr 1
      ring
    · simp [weight,hi]
  unfold err value prob
  simp only [← mul_assoc, div_mul_eq_mul_div, h, ← Finset.sum_div]
  rw [div_div_div_cancel_right₀ hd.ne']


theorem radial (D : E) (R : ℝ) (hR : 0 ≤ R) :
    ∃ q : {y : E // ‖y‖ ≤ R}, ⟪q.val,D⟫ = R * ‖D‖ := by
  by_cases hz : D = 0
  · refine ⟨⟨0,by simpa using hR⟩, by simp [hz]⟩
  have hd := norm_pos_iff.mpr hz
  refine ⟨⟨(R/‖D‖) • D,?_⟩,?_⟩
  · rw [norm_smul,Real.norm_eq_abs,abs_of_nonneg (by positivity : 0 ≤ R/‖D‖),
      div_mul_cancel₀ _ hd.ne']
  · change ⟪(R/‖D‖) • D,D⟫ = _
    rw [real_inner_smul_left,real_inner_self_eq_norm_sq]
    field_simp

noncomputable def scores (k : ι → E) (q : E) (i : ι) : ℝ := ⟪q,k i⟫

noncomputable def factor (k l : ι → E) (R : ℝ) (i j : ι) : ℝ :=
  Real.exp (R * ‖(k i - l i) - (k j - l j)‖)

/-- Proposition 5 in normalized coordinates. No interval assumption on the
decoded values is needed. Negating both value vectors handles the reverse sign. -/
theorem signed_pair_test (k l : ι → E) (v x : ι → ℝ) (R τ : ℝ) (hR : 0 ≤ R) :
    Ordered v x (factor k l R) τ ∧ Ordered (-v) (-x) (factor k l R) τ ↔
    ∀ q : E, ‖q‖ ≤ R → ∀ s : Finset ι, s.Nonempty → ∀ b : ι → ℝ,
      |value s (scores k q) b v - value s (scores l q) b x| ≤ τ := by
  let B := {y : E // ‖y‖ ≤ R}
  let u := fun (q : B) (i : ι) => Real.exp (scores k q.val i - scores l q.val i)
  have hu (q : B) (i : ι) : 0 < u q i := Real.exp_pos _
  have ratio (q : B) (i j : ι) :
      u q i / u q j = Real.exp ⟪q.val,(k i-l i)-(k j-l j)⟫ := by
    simp only [u,scores,inner_sub_right,Real.exp_sub]
  have upper (q : B) (i j : ι) : u q i / u q j ≤ factor k l R i j := by
    rw [ratio,factor,Real.exp_le_exp]
    let D := (k i-l i)-(k j-l j)
    have h := real_inner_mul_inner_self_le q.val D
    rw [real_inner_self_eq_norm_sq,real_inner_self_eq_norm_sq] at h
    refine le_trans ?_ (mul_le_mul_of_nonneg_right q.property (norm_nonneg D))
    apply le_of_sq_le_sq _ (by positivity)
    rw [mul_pow,pow_two ⟪q.val,D⟫]
    exact h
  have hit (i j : ι) : ∃ q : B, u q i / u q j = factor k l R i j := by
    obtain ⟨q,hq⟩ := radial ((k i-l i)-(k j-l j)) R hR
    exact ⟨q,by rw [ratio,hq];rfl⟩
  rw [uniform_absolute v x u (factor k l R) τ hu upper hit]
  constructor
  · intro h q hq s hs b
    obtain ⟨hp,h1⟩ := simplex s hs (scores l q) b
    rw [← change_measure s hs]
    exact h ⟨q,hq⟩ _ hp h1
  · intro h q p hp h1
    obtain ⟨s,b,hs,he⟩ := realize (scores l q.val) p hp h1
    rw [← he]
    unfold u
    rw [change_measure s hs]
    exact h q.val q.property s hs b

end Cache
