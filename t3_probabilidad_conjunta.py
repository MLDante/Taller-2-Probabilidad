"""
T3 - Funciones de Probabilidad Conjunta
Caso Discreto y Caso Continuo
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm

# ─────────────────────────────────────────────
# CASO DISCRETO
# X = número de caras en 2 lanzamientos de moneda
# Y = número de caras en 2 lanzamientos adicionales
# P(X=x, Y=y) definida por tabla
# ─────────────────────────────────────────────

print("=" * 60)
print("CASO DISCRETO: Distribución Conjunta de (X, Y)")
print("=" * 60)

# Valores posibles
x_vals = np.array([0, 1, 2])
y_vals = np.array([0, 1, 2])

# Tabla de probabilidad conjunta P(X=x, Y=y)
# Binomial(2, 0.5) x Binomial(2, 0.5) — independientes
joint_pmf = np.zeros((3, 3))
for i, x in enumerate(x_vals):
    for j, y in enumerate(y_vals):
        joint_pmf[i, j] = stats.binom.pmf(x, 2, 0.5) * stats.binom.pmf(y, 2, 0.5)

print("\nTabla P(X=x, Y=y):")
print(f"{'Y\\X':>6}", end="")
for x in x_vals:
    print(f"  X={x}  ", end="")
print()
for j, y in enumerate(y_vals):
    print(f"Y={y}   ", end="")
    for i in range(len(x_vals)):
        print(f" {joint_pmf[i,j]:.4f} ", end="")
    print()

# Marginales
px = joint_pmf.sum(axis=1)
py = joint_pmf.sum(axis=0)
print(f"\nMarginal P(X): {dict(zip(x_vals, np.round(px,4)))}")
print(f"Marginal P(Y): {dict(zip(y_vals, np.round(py,4)))}")

# Verificación: suma = 1
print(f"\nSuma total de probabilidades: {joint_pmf.sum():.6f}")

# Covarianza y correlación
mu_x = np.sum(x_vals * px)
mu_y = np.sum(y_vals * py)
var_x = np.sum((x_vals - mu_x)**2 * px)
var_y = np.sum((y_vals - mu_y)**2 * py)
cov_xy = sum(x_vals[i] * y_vals[j] * joint_pmf[i, j]
             for i in range(3) for j in range(3)) - mu_x * mu_y
corr_xy = cov_xy / np.sqrt(var_x * var_y) if var_x * var_y > 0 else 0

print(f"\nE[X] = {mu_x:.4f},  E[Y] = {mu_y:.4f}")
print(f"Var(X) = {var_x:.4f}, Var(Y) = {var_y:.4f}")
print(f"Cov(X,Y) = {cov_xy:.4f}  (≈0 porque son independientes)")
print(f"Corr(X,Y) = {corr_xy:.4f}")

# ─── Gráfica discreta ───
fig1, axes = plt.subplots(1, 2, figsize=(13, 5))
fig1.suptitle("Distribución Conjunta Discreta — X,Y ~ Bin(2, 0.5)", fontsize=14, fontweight='bold')

ax = axes[0]
X_g, Y_g = np.meshgrid(x_vals, y_vals)
sc = ax.scatter(X_g.ravel(), Y_g.ravel(), s=joint_pmf.T.ravel()*3000,
                c=joint_pmf.T.ravel(), cmap='Blues', edgecolors='navy', linewidth=1.2)
ax.set_xlabel("X (caras en 2 lanzamientos A)", fontsize=11)
ax.set_ylabel("Y (caras en 2 lanzamientos B)", fontsize=11)
ax.set_title("PMF Conjunta P(X,Y)\n(área proporcional a P)", fontsize=11)
ax.set_xticks(x_vals); ax.set_yticks(y_vals)
plt.colorbar(sc, ax=ax, label="P(X,Y)")

ax2 = axes[1]
colors = ['#2196F3', '#1565C0', '#0D47A1']
bar_x = ax2.bar(x_vals - 0.15, px, 0.28, label='P(X)', color='#2196F3', edgecolor='white')
bar_y = ax2.bar(y_vals + 0.15, py, 0.28, label='P(Y)', color='#FF7043', edgecolor='white')
ax2.set_xlabel("Valor", fontsize=11)
ax2.set_ylabel("Probabilidad", fontsize=11)
ax2.set_title("Distribuciones Marginales", fontsize=11)
ax2.legend(); ax2.set_xticks([0,1,2])
for bar in bar_x: ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
for bar in bar_y: ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig("/home/claude/t3_discreta.png", dpi=150, bbox_inches='tight')
plt.close()
print("\n✓ Gráfica discreta guardada.")

# ─────────────────────────────────────────────
# CASO CONTINUO
# f(x, y) = 6xy²  para 0≤x≤1, 0≤y≤1
# ─────────────────────────────────────────────

print("\n" + "=" * 60)
print("CASO CONTINUO: f(x, y) = 6·x·y²,  0≤x≤1, 0≤y≤1")
print("=" * 60)

# Verificación de la PDF conjunta: integral debe ser 1
from scipy.integrate import dblquad
integ, _ = dblquad(lambda y, x: 6*x*y**2, 0, 1, 0, 1)
print(f"\n∫∫ f(x,y) dx dy = {integ:.6f}  (debe ser 1.0)")

# Marginales
# f_X(x) = ∫₀¹ 6xy² dy = 6x · [y³/3]₀¹ = 2x
# f_Y(y) = ∫₀¹ 6xy² dx = 6y² · [x²/2]₀¹ = 3y²
x_cont = np.linspace(0, 1, 300)
y_cont = np.linspace(0, 1, 300)
f_X = lambda x: 2 * x
f_Y = lambda y: 3 * y**2

print("\nMarginales analíticas:")
print("  f_X(x) = 2x,     0 ≤ x ≤ 1")
print("  f_Y(y) = 3y²,    0 ≤ y ≤ 1")

# E[X], E[Y], Var(X), Var(Y), Cov(X,Y)
EX, _ = dblquad(lambda y, x: x * 6*x*y**2, 0, 1, 0, 1)
EY, _ = dblquad(lambda y, x: y * 6*x*y**2, 0, 1, 0, 1)
EX2, _ = dblquad(lambda y, x: x**2 * 6*x*y**2, 0, 1, 0, 1)
EY2, _ = dblquad(lambda y, x: y**2 * 6*x*y**2, 0, 1, 0, 1)
EXY, _ = dblquad(lambda y, x: x*y * 6*x*y**2, 0, 1, 0, 1)
VarX = EX2 - EX**2
VarY = EY2 - EY**2
CovXY = EXY - EX*EY
CorrXY = CovXY / np.sqrt(VarX * VarY)

print(f"\nE[X]  = {EX:.4f}   (analítico: 2/3 = {2/3:.4f})")
print(f"E[Y]  = {EY:.4f}   (analítico: 3/4 = {3/4:.4f})")
print(f"Var(X) = {VarX:.4f}  (analítico: 1/18 = {1/18:.4f})")
print(f"Var(Y) = {VarY:.4f}  (analítico: 3/80 = {3/80:.4f})")
print(f"Cov(X,Y) = {CovXY:.6f}  (≈0 porque X e Y son independientes)")
print(f"Corr(X,Y) = {CorrXY:.6f}")

# P(X < 0.5, Y < 0.5)
prob, _ = dblquad(lambda y, x: 6*x*y**2, 0, 0.5, 0, 0.5)
print(f"\nP(X < 0.5, Y < 0.5) = {prob:.6f}  (analítico: {6*(0.25/2)*(0.125/3):.6f})")

# ─── Gráfica continua ───
X_m, Y_m = np.meshgrid(x_cont, y_cont)
Z = 6 * X_m * Y_m**2

fig2 = plt.figure(figsize=(14, 5))
fig2.suptitle("Distribución Conjunta Continua — f(x,y) = 6xy²", fontsize=14, fontweight='bold')

# 3D surface
ax1 = fig2.add_subplot(131, projection='3d')
surf = ax1.plot_surface(X_m, Y_m, Z, cmap='Blues', alpha=0.85, linewidth=0)
ax1.set_xlabel("x"); ax1.set_ylabel("y"); ax1.set_zlabel("f(x,y)")
ax1.set_title("PDF Conjunta f(x,y)")
fig2.colorbar(surf, ax=ax1, shrink=0.5)

# Mapa de calor
ax2 = fig2.add_subplot(132)
cp = ax2.contourf(X_m, Y_m, Z, levels=20, cmap='Blues')
ax2.contour(X_m, Y_m, Z, levels=20, colors='navy', linewidths=0.3, alpha=0.5)
fig2.colorbar(cp, ax=ax2, label="f(x,y)")
ax2.set_xlabel("x"); ax2.set_ylabel("y")
ax2.set_title("Mapa de calor — f(x,y)")

# Marginales
ax3 = fig2.add_subplot(133)
ax3.plot(x_cont, f_X(x_cont), '#2196F3', lw=2.5, label=r'$f_X(x)=2x$')
ax3.plot(y_cont, f_Y(y_cont), '#FF7043', lw=2.5, label=r'$f_Y(y)=3y^2$')
ax3.fill_between(x_cont, f_X(x_cont), alpha=0.15, color='#2196F3')
ax3.fill_between(y_cont, f_Y(y_cont), alpha=0.15, color='#FF7043')
ax3.set_xlabel("Valor"); ax3.set_ylabel("Densidad")
ax3.set_title("Densidades Marginales")
ax3.legend(); ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("/home/claude/t3_continua.png", dpi=150, bbox_inches='tight')
plt.close()
print("✓ Gráfica continua guardada.")
print("\n✓ T3 completado exitosamente.")
