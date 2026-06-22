# Dual Based Proximal Gradient Methods for Total Variation Minimization

Bachelor's Thesis — Universität Konstanz | Maksim Behr

DPG and FDPG applied to 1D/2D denoising via Total Variation regularization.

---

## Results

### 2D (Shepp-Logan Phantom, 400 × 400)

![Denoising result](Figure_1.png)



---

## Files

```
methodsBA.py            — soft-thresholding, TV, DPG1D, DPG2D
1D_Variation_Dnoise.py  — 1D experiment
2D_Variation_Dnoise.py  — 2D experiment
```

---

## Usage

Requires `numpy`, `matplotlib`, `scikit-image`.

```bash
python 1D_Variation_Dnoise.py
python 2D_Variation_Dnoise.py  # ~1–2 min on a laptop
```