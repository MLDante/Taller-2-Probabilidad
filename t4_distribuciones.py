"""
T4 - Distribuciones de Probabilidad
  1. Bernoulli / Binomial (dado no alterado, aparezca 3)
  2. Poisson (accidentes en intersección)
  3. Normal (Ejemplo 6.2 del Walpole - p.178)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from scipy.stats import binom, poisson, norm

# ══════════════════════════════════════════════════════════════
# 1. BERNOULLI / BINOMIAL
#    n=5 lanzamientos, p=P(sacar 3)=1/6
# ══════════════════════════════════════════════════════════════
print("=" * 60)
print("1. DISTRIBUCIÓN BINOMIAL — Lanzamiento de dado")
print("   P(aparezca '3') = 1/6, n = 5 lanzamientos")
print("=" * 60)

n, p = 5, 1/6
dist_binom = binom(n, p)

# i) P(X=2)
p_exacto_2 = dist_binom.pmf(2)
# Forma manual: C(5,2)*(1/6)^2*(5/6)^3
import math
manual = math.comb(5,2) * (1/6)**2 * (5/6)**3
print(f"\ni)  P(X = 2) = C(5,2)·(1/6)²·(5/6)³")
print(f"             = {math.comb(5,2)} × {(1/6)**2:.6f} × {(5/6)**3:.6f}")
print(f"             = {p_exacto_2:.6f}  ≈  {p_exacto_2*100:.2f}%")

# ii) P(X ≤ 1) = P(X=0) + P(X=1)
p_maximo_1 = dist_binom.cdf(1)
print(f"\nii) P(X ≤ 1) = P(X=0) + P(X=1)")
print(f"             = {dist_binom.pmf(0):.6f} + {dist_binom.pmf(1):.6f}")
print(f"             = {p_maximo_1:.6f}  ≈  {p_maximo_1*100:.2f}%")

# iii) P(X ≥ 2) = 1 - P(X ≤ 1)
p_almenos_2 = 1 - dist_binom.cdf(1)
print(f"\niii)P(X ≥ 2) = 1 − P(X ≤ 1)")
print(f"             = 1 − {p_maximo_1:.6f}")
print(f"             = {p_almenos_2:.6f}  ≈  {p_almenos_2*100:.2f}%")

# Tabla completa
print("\nTabla PMF completa:")
print(f"  {'k':>3}  {'P(X=k)':>10}  {'P(X≤k)':>10}")
for k in range(n+1):
    print(f"  {k:>3}  {dist_binom.pmf(k):>10.6f}  {dist_binom.cdf(k):>10.6f}")

# Gráfica
fig1, axes = plt.subplots(1, 2, figsize=(12, 5))
fig1.suptitle("Distribución Binomial — n=5, p=1/6 (aparezca '3')", fontsize=13, fontweight='bold')

k_vals = np.arange(0, n+1)
probs = dist_binom.pmf(k_vals)

colors_bar = ['#1976D2'] * (n+1)
colors_bar[2] = '#E53935'   # X=2 resaltado
ax = axes[0]
bars = ax.bar(k_vals, probs, color=colors_bar, edgecolor='white', linewidth=1.2, width=0.6)
ax.axhline(0, color='black', linewidth=0.5)
for bar, prob in zip(bars, probs):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.002,
            f'{prob:.4f}', ha='center', va='bottom', fontsize=9)
ax.set_xlabel("k (número de veces que aparece '3')", fontsize=10)
ax.set_ylabel("P(X = k)", fontsize=10)
ax.set_title("PMF — P(X=k)", fontsize=11)
ax.set_xticks(k_vals)
patch_red = mpatches.Patch(color='#E53935', label=f'P(X=2) = {p_exacto_2:.4f}')
ax.legend(handles=[patch_red])

ax2 = axes[1]
cdf_vals = dist_binom.cdf(k_vals)
ax2.step(k_vals, cdf_vals, where='post', color='#1565C0', lw=2.5, label='CDF F(k)')
ax2.scatter(k_vals, cdf_vals, color='#1565C0', zorder=5, s=60)
ax2.axhline(p_maximo_1, color='#FF7043', ls='--', lw=1.5, label=f'P(X≤1)={p_maximo_1:.4f}')
ax2.axhline(1-p_almenos_2, color='#43A047', ls='--', lw=1.5, label=f'P(X≥2)={p_almenos_2:.4f}')
ax2.set_xlabel("k", fontsize=10); ax2.set_ylabel("F(k) = P(X ≤ k)", fontsize=10)
ax2.set_title("CDF — F(k)", fontsize=11); ax2.set_xticks(k_vals)
ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/t4_binomial.png", dpi=150, bbox_inches='tight')
plt.close()
print("✓ Gráfica Binomial guardada.")

# ══════════════════════════════════════════════════════════════
# 2. POISSON
#    λ = n·p = 1000 × 0.001 = 1
#    P(X ≥ 2) = 1 - P(X=0) - P(X=1)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("2. DISTRIBUCIÓN POISSON — Accidentes en intersección")
print("   p=0.001, n=1000  →  λ = n·p = 1.0")
print("=" * 60)

lam = 1000 * 0.001   # = 1.0
dist_pois = poisson(lam)

p0 = dist_pois.pmf(0)
p1 = dist_pois.pmf(1)
p_geq2 = 1 - p0 - p1

print(f"\nP(X=0) = e^(-1)·1⁰/0! = {p0:.6f}")
print(f"P(X=1) = e^(-1)·1¹/1! = {p1:.6f}")
print(f"\nP(X ≥ 2) = 1 − P(X=0) − P(X=1)")
print(f"         = 1 − {p0:.6f} − {p1:.6f}")
print(f"         = {p_geq2:.6f}  ≈  {p_geq2*100:.2f}%")

fig2, axes = plt.subplots(1, 2, figsize=(12, 5))
fig2.suptitle(f"Distribución Poisson — λ = {lam} (accidentes)", fontsize=13, fontweight='bold')

k_p = np.arange(0, 8)
probs_p = dist_pois.pmf(k_p)
colors_p = ['#E53935' if k >= 2 else '#78909C' for k in k_p]

ax = axes[0]
bars = ax.bar(k_p, probs_p, color=colors_p, edgecolor='white', linewidth=1.2, width=0.6)
for bar, prob in zip(bars, probs_p):
    if prob > 0.005:
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.003,
                f'{prob:.4f}', ha='center', va='bottom', fontsize=9)
ax.set_xlabel("k (número de accidentes)", fontsize=10)
ax.set_ylabel("P(X = k)", fontsize=10)
ax.set_title("PMF — Poisson(λ=1)", fontsize=11)
ax.set_xticks(k_p)
red_patch = mpatches.Patch(color='#E53935', label=f'P(X≥2) = {p_geq2:.4f}')
grey_patch = mpatches.Patch(color='#78909C', label=f'P(X<2) = {1-p_geq2:.4f}')
ax.legend(handles=[red_patch, grey_patch])

ax2 = axes[1]
k_fine = np.arange(0, 8)
ax2.step(k_fine, dist_pois.cdf(k_fine), where='post', color='#1565C0', lw=2.5)
ax2.axhline(1-p_geq2, color='#78909C', ls='--', lw=1.5, label=f'P(X≤1)={1-p_geq2:.4f}')
ax2.scatter(k_fine, dist_pois.cdf(k_fine), color='#1565C0', zorder=5, s=60)
ax2.fill_between([0,1], [0,0], [dist_pois.cdf(0), dist_pois.cdf(1)],
                 step='post', alpha=0.3, color='#78909C', label='Región X<2')
ax2.set_xlabel("k", fontsize=10); ax2.set_ylabel("F(k)", fontsize=10)
ax2.set_title("CDF — Poisson(λ=1)", fontsize=11)
ax2.set_xticks(k_fine); ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("/home/claude/t4_poisson.png", dpi=150, bbox_inches='tight')
plt.close()
print("✓ Gráfica Poisson guardada.")

# ══════════════════════════════════════════════════════════════
# 3. DISTRIBUCIÓN NORMAL
#    Ejemplo 6.2 del Walpole (p.178)
#    X ~ N(μ=50, σ=10)  (notas de un examen)
#    a) P(X<45)   b) P(40<X<58)   c) P(X>60)
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("3. DISTRIBUCIÓN NORMAL — Ejemplo 6.2 Walpole p.178")
print("   X ~ N(μ=50, σ=10)  — notas de un examen")
print("=" * 60)

mu, sigma = 50, 10
dist_norm = norm(mu, sigma)

# Estandarización: Z = (X - μ)/σ
def z_score(x): return (x - mu) / sigma

# a) P(X < 45)
z_a = z_score(45)
p_a = dist_norm.cdf(45)
print(f"\na) P(X < 45):")
print(f"   Z = (45 - {mu}) / {sigma} = {z_a:.2f}")
print(f"   P(Z < {z_a:.2f}) = {p_a:.4f}  ≈  {p_a*100:.2f}%")

# b) P(40 < X < 58)
z_b1, z_b2 = z_score(40), z_score(58)
p_b = dist_norm.cdf(58) - dist_norm.cdf(40)
print(f"\nb) P(40 < X < 58):")
print(f"   Z1 = (40-{mu})/{sigma} = {z_b1:.2f},  Z2 = (58-{mu})/{sigma} = {z_b2:.2f}")
print(f"   P({z_b1:.2f} < Z < {z_b2:.2f}) = {dist_norm.cdf(58):.4f} - {dist_norm.cdf(40):.4f}")
print(f"                        = {p_b:.4f}  ≈  {p_b*100:.2f}%")

# c) P(X > 60)
z_c = z_score(60)
p_c = 1 - dist_norm.cdf(60)
print(f"\nc) P(X > 60):")
print(f"   Z = (60-{mu})/{sigma} = {z_c:.2f}")
print(f"   P(Z > {z_c:.2f}) = 1 - P(Z < {z_c:.2f}) = 1 - {dist_norm.cdf(60):.4f}")
print(f"                = {p_c:.4f}  ≈  {p_c*100:.2f}%")

# ─── Gráfica normal ───
fig3, axes = plt.subplots(1, 3, figsize=(15, 5))
fig3.suptitle(r"Distribución Normal — $X \sim \mathcal{N}(50,\, 10^2)$ — Ejemplo 6.2 Walpole",
              fontsize=13, fontweight='bold')

x_plot = np.linspace(mu - 4*sigma, mu + 4*sigma, 500)
y_plot = dist_norm.pdf(x_plot)

titles = ["a) P(X < 45)", "b) P(40 < X < 58)", "c) P(X > 60)"]
fills = [
    (x_plot[x_plot < 45], y_plot[x_plot < 45], '#E53935', f'P = {p_a:.4f}'),
    (x_plot[(x_plot > 40) & (x_plot < 58)], y_plot[(x_plot > 40) & (x_plot < 58)], '#FF7043', f'P = {p_b:.4f}'),
    (x_plot[x_plot > 60], y_plot[x_plot > 60], '#7B1FA2', f'P = {p_c:.4f}'),
]

for ax, title, (xf, yf, color, label) in zip(axes, titles, fills):
    ax.plot(x_plot, y_plot, '#1565C0', lw=2.5)
    ax.fill_between(xf, yf, color=color, alpha=0.55, label=label)
    ax.axvline(mu, color='#1565C0', ls='--', lw=1.2, alpha=0.6, label=f'μ={mu}')
    ax.set_xlabel("x", fontsize=10); ax.set_ylabel("f(x)", fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("/home/claude/t4_normal.png", dpi=150, bbox_inches='tight')
plt.close()
print("✓ Gráfica Normal guardada.")
print("\n✓ T4 completado exitosamente.")
