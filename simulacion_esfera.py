import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.colors as mcolors
import streamlit as st

# ── Configuración de página ──────────────────────────────────────────────────
st.set_page_config(
    page_title="Campo Eléctrico — Esfera Dieléctrica",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Campo Eléctrico en una Esfera Dieléctrica")
st.markdown("""
Una esfera de material dieléctrico de radio $a$ inmersa en un campo eléctrico uniforme $E_0$.  
Selecciona las permitividades relativas para ver cómo se distorsiona el campo.
""")

# ── Parámetros fijos ─────────────────────────────────────────────────────────
a    = 1.0
Eo   = 1.0
Emax = 3.0

# ── Controles en la barra lateral ────────────────────────────────────────────
st.sidebar.header("Parámetros")

eps_r_vals   = [1, 2, 5, 10, 20, 50, 100]
eps_rsp_vals = [1, 2, 5, 10, 20, 50, 100]

eps_r = st.sidebar.selectbox(
    "ε_r  (exterior)",
    options=eps_r_vals,
    index=0
)

eps_rsp_label = st.sidebar.selectbox(
    "ε_e  (esfera)",
    options=eps_rsp_vals + ["∞ (conductora)"],
    index=0
)
eps_rsp = float('inf') if eps_rsp_label == "∞ (conductora)" else int(eps_rsp_label)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Ecuaciones del campo**

*Exterior* (ρ > a):

$$E_r = -\\frac{3(ε_r-ε_e)\\,a^3 E_0\\,rz}{(2ε_r+ε_e)\\,ρ^5}$$

$$E_z = E_0 - \\frac{(ε_r-ε_e)\\,a^3 E_0\\,(2z^2-r^2)}{(2ε_r+ε_e)\\,ρ^5}$$

*Interior* (ρ < a):

$$\\vec{E}_{int} = \\frac{3\\,ε_r}{2ε_r+ε_e}\\,E_0\\,\\hat{z}$$
""")

# ── Función de color HSV ─────────────────────────────────────────────────────
def huefunc_array(x):
    H = np.where(x > 1, 0.0, np.where(x < 0, 0.75, 0.75 * (1 - x)))
    S = np.ones_like(H)
    V = np.ones_like(H)
    HSV = np.stack((H, S, V), axis=-1)
    return mcolors.hsv_to_rgb(HSV)

# ── Cálculo y gráfica ────────────────────────────────────────────────────────
@st.cache_data
def compute_field(eps_r, eps_rsp):
    nr = nz = 300
    r = np.linspace(-3, 3, nr)
    z = np.linspace(-3, 3, nz)
    R, Z = np.meshgrid(r, z, indexing='xy')
    Rnorm = np.hypot(R, Z)

    Er = np.zeros_like(R)
    Ez = np.zeros_like(Z)

    inside  = Rnorm < a
    outside = ~inside

    # Interior
    if not np.isinf(eps_rsp):
        Ez[inside] = 3 * eps_r * Eo / (2 * eps_r + eps_rsp)

    # Exterior
    if np.isinf(eps_rsp):
        coef = a**3 * Eo
        Er[outside] =  3 * coef * R[outside] * Z[outside] / Rnorm[outside]**5
        Ez[outside] = Eo + coef * (2 * Z[outside]**2 - R[outside]**2) / Rnorm[outside]**5
    else:
        coef = (eps_r - eps_rsp) * a**3 * Eo / (2 * eps_r + eps_rsp)
        Er[outside] = -3 * coef * R[outside] * Z[outside] / Rnorm[outside]**5
        Ez[outside] = Eo - coef * (2 * Z[outside]**2 - R[outside]**2) / Rnorm[outside]**5

    return R, Z, Er, Ez

R, Z, Er, Ez = compute_field(eps_r, eps_rsp)
Emag  = np.hypot(Er, Ez)
ratio = Emag / Emax
img   = huefunc_array(ratio)

# Vectores normalizados (submuestra para claridad)
skip = (slice(None, None, 15), slice(None, None, 15))
Er_u = np.zeros_like(Er)
Ez_u = np.zeros_like(Ez)
mask = Emag > 0
Er_u[mask] = Er[mask] / Emag[mask]
Ez_u[mask] = Ez[mask] / Emag[mask]

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(11, 5.5),
    gridspec_kw={'width_ratios': [5, 0.25]}
)
fig.patch.set_facecolor('#0e1117')
ax1.set_facecolor('#0e1117')
ax2.set_facecolor('#0e1117')

# Imagen del campo
ax1.imshow(img, extent=[-3, 3, -3, 3], origin='lower', aspect='equal')

# Flechas
ax1.quiver(
    R[skip], Z[skip],
    Er_u[skip], Ez_u[skip],
    color='white', pivot='mid', scale=22, alpha=0.75,
    width=0.003
)

# Círculo de la esfera
ax1.add_patch(Circle((0, 0), a, edgecolor='white', fill=False, lw=2))

ax1.set_xlabel(r'$r/a$', color='white', fontsize=12)
ax1.set_ylabel(r'$z/a$', color='white', fontsize=12)
titulo = "Conductora (ε_e → ∞)" if np.isinf(eps_rsp) else f"ε_r = {eps_r},  ε_e = {eps_rsp}"
ax1.set_title(f"Campo Eléctrico — {titulo}", color='white', fontsize=13, pad=10)
ax1.set_xlim(-3, 3); ax1.set_ylim(-3, 3)
ax1.tick_params(colors='white')
for spine in ax1.spines.values():
    spine.set_edgecolor('white')

# Leyenda de colores
y_legend      = np.linspace(0, 3, 300)
ratio_legend  = y_legend / 3
colors_legend = huefunc_array(ratio_legend)
legend_img    = np.tile(colors_legend[:, None, :], (1, 1, 1))
ax2.imshow(legend_img, extent=[0, 1, 0, 3], origin='lower', aspect='auto')
ax2.set_xticks([])
ax2.set_yticks([0, 1, 2, 3])
ax2.set_yticklabels(['0', '1', '2', '≥3'], color='white')
ax2.set_ylabel(r'$|\vec{E}|\,/\,E_0$', color='white', fontsize=11)
ax2.set_title("Leyenda", color='white', fontsize=11)
for spine in ax2.spines.values():
    spine.set_edgecolor('white')

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

# ── Nota al pie ──────────────────────────────────────────────────────────────
st.caption("Campo calculado en coordenadas cilíndricas (r, z). El círculo indica la superficie de la esfera (ρ = a).")
