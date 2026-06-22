# Dual Based Proximal Gradient Methods for Total Variation Minimization

Bachelor's Thesis — Universität Konstanz | Maksim Behr

DPG and FDPG applied to 1D/2D denoising via Total Variation regularization.

---

## Results

### 2D (Shepp-Logan Phantom, 400 × 400)

| | PSNR |
|---|---|
| Noisy (σ = 0.15) | 16.48 dB |
| FDPG denoised (λ = 0.15, 1000 iter) | 33.68 dB |

![Denoising result](Figure_1.png)

### 1D

DPG vs. FDPG on a piecewise-sinusoidal signal with a jump (n = 750, λ = 2, σ = 0.3). FDPG's O(1/k²) rate converges in far fewer iterations than DPG's O(1/k).

---

## Files

```
methodsBA.py            — soft-thresholding, TV, DPG1D, DPG2D
1D_Variation_Dnoise.py  — 1D experiment
2D_Variation_Dnoise.py  — 2D experiment (saves denoising_result.pdf)
```

---

## Usage

Requires `numpy`, `matplotlib`, `scikit-image`.

```bash
python 1D_Variation_Dnoise.py
python 2D_Variation_Dnoise.py  # ~1–2 min on a laptop
```
