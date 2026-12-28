module

public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Positivity
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring

@[expose] public section

namespace Cache

/-- The scalar test retains both endpoint conditions, including a zero coefficient. -/
def Cone (x m y : ℝ) : Prop :=
  0 ≤ x ∧ 0 ≤ y ∧ (0 ≤ m ∨ m^2 ≤ 4*x*y)

theorem cone_iff (x m y : ℝ) :
    Cone x m y ↔ ∀ a b : ℝ, 0 ≤ a → 0 ≤ b → 0 ≤ x*a^2 + m*a*b + y*b^2 := by
  constructor
  · rintro ⟨hx, hy, hm⟩ a b ha hb
    rcases hm with h|h
    · positivity
    have h₁ : (m*a*b)^2 ≤ (x*a^2 + y*b^2)^2 := by
      nlinarith only [mul_le_mul_of_nonneg_right h (sq_nonneg (a*b)),
        sq_nonneg (x*a^2 - y*b^2)]
    have h₂ : 0 ≤ x*a^2 + y*b^2 := by positivity
    by_contra! hn
    nlinarith only [h₁, hn, h₂, mul_pos (show 0 < -(x*a^2 + m*a*b + y*b^2) by linarith)
      (show 0 < x*a^2 + y*b^2 - m*a*b by linarith)]
  · intro h
    have hx : 0 ≤ x := by simpa using h 1 0 (by norm_num) le_rfl
    have hy : 0 ≤ y := by simpa using h 0 1 le_rfl (by norm_num)
    refine ⟨hx, hy, ?_⟩
    by_cases hm : 0 ≤ m
    · exact Or.inl hm
    right
    by_contra! hf
    have hm' : 0 ≤ -m := by linarith
    rcases hx.eq_or_lt with h₁|h₁
    · rcases hy.eq_or_lt with h₂|h₂
      · have hh := h 1 1 (by norm_num) (by norm_num)
        nlinarith
      · nlinarith only [h (2*y) (-m) (by positivity) hm',
          mul_pos h₂ (sub_pos.mpr hf)]
    · nlinarith only [h (-m) (2*x) hm' (by positivity),
        mul_pos h₁ (sub_pos.mpr hf)]

theorem unit_iff (x m y : ℝ) :
    Cone x m y ↔ ∀ t : ℝ, 0 ≤ t → t ≤ 1 → 0 ≤ x*(1-t)^2 + m*(1-t)*t + y*t^2 := by
  rw [cone_iff]
  constructor
  · exact fun h t h0 h1 => h (1-t) t (sub_nonneg.mpr h1) h0
  · intro h a b ha hb
    rcases (add_nonneg ha hb).eq_or_lt with he|hp
    · have ha' : a = 0 := by linarith
      have hb' : b = 0 := by linarith
      simp [ha',hb']
    have ht := h (b/(a+b)) (by positivity) (by rw [div_le_iff₀ hp]; linarith)
    field_simp at ht
    linarith

/-- Paper 13, Proposition 5. G is the positive ratio of the two tilts. -/
def Test (b A B G τ : ℝ) : Prop :=
  let c := τ - b
  let c₁ := c - A + B
  let M := c + B - G*(A-c)
  0 ≤ c ∧ 0 ≤ c₁ ∧ (0 ≤ M ∨ M^2 ≤ 4*c*G*c₁)

theorem test_iff (b A B G τ : ℝ) (hG : 0 < G) :
    Test b A B G τ ↔ ∀ t : ℝ, 0 ≤ t → t ≤ 1 →
      b + A*G*t / (1+(G-1)*t) - B*t ≤ τ := by
  let c := τ - b
  let c₁ := c - A + B
  let M := c + B - G*(A-c)
  have aux : Test b A B G τ ↔ Cone c M (G*c₁) := by
    unfold Cone
    rw [mul_nonneg_iff_of_pos_left hG, ← mul_assoc (4*c) G c₁]
    rfl
  rw [aux, unit_iff]
  refine forall_congr' fun t => forall_congr' fun ht => forall_congr' fun ht' => ?_
  have hp : 0 < 1 + (G-1)*t := by
    rcases ht.eq_or_lt with h|h
    · rw [← h];norm_num
    · nlinarith [mul_pos hG h]
  rw [sub_le_iff_le_add, add_comm b, ← le_sub_iff_add_le, div_le_iff₀ hp]
  unfold M c₁ c
  constructor <;> intro h <;> linarith

end Cache
