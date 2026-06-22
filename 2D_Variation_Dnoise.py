import numpy as np
import matplotlib.pyplot as plt
from methods import DPG2D
from skimage import data

# ── Ground truth ──────────────────────────────────────────────────────────────
image = data.shepp_logan_phantom()   # (400, 400), values in [0, 1]

# ── Noise configuration ───────────────────────────────────────────────────────
mean    = 0
std_dev = 0.15
np.random.seed(42)
noise       = np.random.normal(mean, std_dev, size=image.shape)
image_noisy = image + noise

# ── Optimisation parameters ───────────────────────────────────────────────────
lambd  = 0.15
itmax  = 1000
method = 'FDPG'

# ── Run denoising ─────────────────────────────────────────────────────────────
image_denoised, gradient_norms = DPG2D(image_noisy, lambd=lambd,
                                       itmax=itmax, method=method)

# ── Quality metrics ───────────────────────────────────────────────────────────
def psnr(ref, img):
    mse = np.mean((ref - img) ** 2)
    return 10 * np.log10(1.0 / mse) if mse > 0 else float('inf')

psnr_noisy    = psnr(image, image_noisy)
psnr_denoised = psnr(image, image_denoised)

# ── Single combined plot ───────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 5))

axes[0].imshow(image,          cmap='gray', vmin=0, vmax=1)
axes[0].set_title('Ground Truth')
axes[0].axis('off')

axes[1].imshow(image_noisy,    cmap='gray', vmin=0, vmax=1)
axes[1].set_title('Noisy Image')
axes[1].axis('off')

axes[2].imshow(image_denoised, cmap='gray', vmin=0, vmax=1)
axes[2].set_title('Denoised Image')
axes[2].axis('off')


plt.tight_layout(rect=[0, 0, 1, 1])
plt.savefig('denoising_result.pdf', bbox_inches='tight')
plt.show()


if x == 1:
    # Problem configuration
    config = (
        f'Method: {method}     '
        f'Noise: $\\mathcal{{N}}({mean},\\, {std_dev}^2)$     '
        f'$\\lambda = {lambd}$     '
        f'Iterations: {len(gradient_norms)}/{itmax}'
    )
    fig.text(0.5, 0.01, config, ha='center', va='bottom', fontsize=10,
            bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow',
                    edgecolor='gray', alpha=0.85))