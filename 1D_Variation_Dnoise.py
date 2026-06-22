import numpy as np
import matplotlib.pyplot as plt
from methods import DPG1D

n = 750 # Signal length
y0 = np.zeros(n-1) #initial guess

# chose test signal
#chosen_signal = 'step'
chosen_signal = 'continuous_jump'

if chosen_signal == 'step':
    itmax = 12000
    
    # Build signal
    signal = np.zeros(n)
    signal[0:100] = 2
    signal[100:150] = 0.5    
    signal[150:300] = 4
    signal[300:350] = 3.5
    signal[350:500] = -2
    signal[500:550] = -2.5   
    signal[550:650] = 1
    signal[650:750] = 6
    
    # Add noise
    signal_noisy = signal + np.random.normal(0, 0.3, n) 
        
if chosen_signal == 'continuous_jump':
    itmax = 10000
    
    # Build signal
    t = np.linspace(0, 4*np.pi, n)
    signal = np.sin(t) * 2
    signal[375:] += 4 # jump
    
    # Add noise
    signal_noisy = signal + np.random.normal(0, 0.3, n)

## Signal plots 
x_values = np.arange(n)

# Plot true signal
plt.plot(x_values, signal, color='k')
plt.grid(True)
plt.show()

# Plot noisy signal
plt.plot(x_values, signal_noisy, color='k')
plt.grid(True)
plt.show()

# Set penalty weight  
lambd = 2
    
# Apply DPG with parameter lambd
DPG_vector = DPG1D(signal_noisy,y0,lambd=lambd,itmax=itmax,method='DPG')

d_predict_DPG = DPG_vector[0] # Denoised signal
gradient_norms_DPG = DPG_vector[1] # Gradient mapping norms

# Apply FDPG with parameter lambd
FDPG_vector = DPG1D(signal_noisy,y0,lambd=lambd,itmax=itmax,method='FDPG')

d_predict_FDPG = FDPG_vector[0] # Denoised signal
gradient_norms_FDPG = FDPG_vector[1] # Gradient mapping norms

# Prepare Plotting
k_values_DPG = np.arange(1, len(gradient_norms_DPG) + 1)
k_values_FDPG = np.arange(1, len(gradient_norms_FDPG) + 1)
fig, ax = plt.subplots(figsize=(10, 6))

# Plot DPG and FDPG Gradient Norms
ax.plot(k_values_DPG, gradient_norms_DPG, color='b', 
        linewidth=2, label=f"DPG (λ = {lambd})")
ax.plot(k_values_FDPG, gradient_norms_FDPG, color='r', 
        linewidth=2, label=f"FDPG (λ = {lambd})")

# Mark endpoint if DPG stopped early
if len(gradient_norms_DPG) < itmax:
    ax.scatter(k_values_DPG[-1], gradient_norms_DPG[-1], 
               color='b', s=80, marker='o', zorder=5, label='DPG stopped')

# Mark endpoint if FDPG stopped early
if len(gradient_norms_FDPG) < itmax:
    ax.scatter(k_values_FDPG[-1], gradient_norms_FDPG[-1], 
               color='r', s=80, marker='o', zorder=5, label='FDPG stopped')

# Formatting
ax.set_yscale('log')
ax.set_ylabel(r'$\|G^{f,g}_L(y^k)\|_2$ (log scale)')
ax.set_xlabel(f"Iteration k (max: {itmax})")
ax.set_title(f"Convergence Comparison: Norm of the Gradient mapping (λ = {lambd})")
ax.grid(True, which="both", ls="-", alpha=0.5)
ax.legend()

plt.show()

############################ Plot denoised signals ############################

plt.plot(x_values, d_predict_DPG, color='k') # DPG
plt.title(r'DPG for $\lambda$ = 'f"{lambd}")
plt.grid(True)
plt.show()

plt.plot(x_values, d_predict_FDPG, color='k') # FDPG
plt.title(r'FDPG for $\lambda$ = 'f"{lambd}")
plt.grid(True)
plt.show()