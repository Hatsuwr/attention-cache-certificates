module

public import P13Cache.Bank

@[expose] public section
namespace Cache

theorem test_mono {b A B g G τ : ℝ} (ha : 0 ≤ A) (hg : 0 < g) (hle : g ≤ G)
    (h : Test b A B G τ) : Test b A B g τ := by
  have hG := hg.trans_le hle
  rw [test_iff _ _ _ _ _ hg]
  intro t ht he
  have dl : 0 < 1+(g-1)*t := by
    rcases ht.eq_or_lt with hh|hh
    · rw [← hh];norm_num
    · nlinarith [mul_pos hg hh]
  have dr : 0 < 1+(G-1)*t := by nlinarith [mul_le_mul_of_nonneg_right hle ht]
  apply le_trans _ ((test_iff _ _ _ _ _ hG).mp h t ht he)
  gcongr _ + ?_ - _
  rw [div_le_div_iff₀ dl dr]
  nlinarith only [mul_nonneg (mul_nonneg ha ht)
    (mul_nonneg (sub_nonneg.mpr hle) (sub_nonneg.mpr he))]

variable {ι Q : Type*} [Fintype ι]

/-- Each ordered pair is oriented by its original values. -/
def Ordered (v x : ι → ℝ) (G : ι → ι → ℝ) (τ : ℝ) : Prop :=
  ∀ i j, v j ≤ v i → Test (v j - x j) (v i - v j) (x i - x j) (G i j) τ

omit [Fintype ι] in
theorem ordered_pairs (v x u : ι → ℝ) (G : ι → ι → ℝ) (τ : ℝ)
    (hu : ∀ i, 0 < u i) (upper : ∀ i j, u i/u j ≤ G i j)
    (h : Ordered v x G τ) : Pairs v x u τ := by
  have good (i j : ι) (hv : v j ≤ v i) :=
    test_mono (sub_nonneg.mpr hv) (div_pos (hu i) (hu j)) (upper i j) (h i j hv)
  intro i j
  rcases le_total (v j) (v i) with h'|h'
  · exact good i j h'
  apply (pair_iff _ _ _ _ _ _ _ (hu i) (hu j)).mpr
  intro t h0 h1
  have hr := (pair_iff _ _ _ _ _ _ _ (hu j) (hu i)).mp
    (good j i h') (1-t) (by linarith) (by linarith)
  linarith

/-- The maximizing query can be different on every pair. -/
theorem uniform_signed (v x : ι → ℝ) (u : Q → ι → ℝ) (G : ι → ι → ℝ) (τ : ℝ)
    (hu : ∀ q i, 0 < u q i) (upper : ∀ q i j, u q i / u q j ≤ G i j)
    (hit : ∀ i j, ∃ q, u q i / u q j = G i j) :
    Ordered v x G τ ↔
    ∀ q, ∀ p : ι → ℝ, (∀ i, 0 ≤ p i) → ∑ i, p i = 1 → err v x (u q) p ≤ τ := by
  constructor
  · intro h q
    exact (exact_signed _ _ _ _ (hu q)).mp
      (ordered_pairs v x (u q) G τ (hu q) (upper q) h)
  · intro h i j _
    obtain ⟨q,hq⟩ := hit i j
    rw [← hq]
    exact (exact_signed _ _ _ _ (hu q)).mpr (h q) i j

theorem uniform_absolute (v x : ι → ℝ) (u : Q → ι → ℝ) (G : ι → ι → ℝ) (τ : ℝ)
    (hu : ∀ q i, 0 < u q i) (upper : ∀ q i j, u q i / u q j ≤ G i j)
    (hit : ∀ i j, ∃ q, u q i / u q j = G i j) :
    Ordered v x G τ ∧ Ordered (-v) (-x) G τ ↔
    ∀ q, ∀ p : ι → ℝ, (∀ i, 0 ≤ p i) → ∑ i, p i = 1 → |err v x (u q) p| ≤ τ := by
  have rev (q : Q) (p : ι → ℝ) : err (-v) (-x) (u q) p = - err v x (u q) p := by
    simp only [err,Pi.neg_apply,mul_neg,Finset.sum_neg_distrib,neg_div]
    ring
  rw [uniform_signed v x u G τ hu upper hit, uniform_signed (-v) (-x) u G τ hu upper hit]
  constructor
  · rintro ⟨h₁,h₂⟩ q p hp hp'
    have h := h₂ q p hp hp'
    rw [rev] at h
    exact abs_le.mpr ⟨by linarith,h₁ q p hp hp'⟩
  · intro h
    exact ⟨fun q p hp hp' => (abs_le.mp (h q p hp hp')).2,
      fun q p hp hp' => by rw [rev]; linarith [(abs_le.mp (h q p hp hp')).1]⟩

end Cache
