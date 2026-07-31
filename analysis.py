import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr, pearsonr, ks_2samp, chisquare, shapiro

def plot_cleaned_calibration(lbl, v_ideal, v_hw, v_fitted, title="The Kingston Constant: Signal Mapping & Decay", labels=['Ideal (Theory)', 'Real HW (Kingston)', 'Calibrated Sim', 'Kingston Variance'], save=True):
    # 1. Sort indices based on the Ideal values to create a smooth curve
    sort_idx = np.argsort(v_ideal)
    
    x = np.arange(len(v_ideal))
    plt.figure(figsize=(10, 6))
    
    # 2. Plot as smooth curves
    plt.plot(x, v_ideal[sort_idx], label=labels[0], color='green', alpha=0.3, linewidth=1) # 'Ideal (Theory)'
    plt.plot(x, v_hw[sort_idx], 'o', label=labels[1], color='red', markersize=3, alpha=0.6) # 'Real HW (Kingston)'
    plt.plot(x, v_fitted[sort_idx], label=labels[2], color='blue', linewidth=2) # 'Calibrated Sim'
    
    # 3. Fill the Residual Error
    if len (labels) > 3 :
        plt.fill_between(x, v_hw[sort_idx], v_fitted[sort_idx], color='blue', alpha=0.2, label=labels[3])
    
    if title :
        plt.title(title, fontsize=14)
    plt.xlabel("Probes (Sorted by Theoretical Magnitude)", fontsize=12)
    plt.ylabel("Dot Product Value", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.2)
    if save:
        plt.savefig(f'calibration-sorted-{lbl}.png')
    plt.show()

def plot_calibration_lines(lbl, v_np, v_sim, v_hw, v_fit):
    #plt.figure(figsize=(10, 5))
    x = range(len(v_np))
    
    plt.plot(x, v_np, 'o--', label='Classic (NumPy)', color='gray')
    plt.plot(x, v_sim, 's-', label='Ideal Sampler', color='green')
    plt.plot(x, v_hw, 'D-', label='Real Hardware', color='red')
    plt.plot(x, v_fit, 'D-', label='Fitted Sampler', color='blue')
    
    # Optional: fill the gap to highlight the error
    #plt.fill_between(x, v_sim, v_hw, color='red', alpha=0.1)
    # Change from (x, v_np, v_sim) to (x, v_hw, v_fit)
    plt.fill_between(x, v_hw, v_fit, color='blue', alpha=0.1, label='Residual Error')
    
    plt.title("Calibration Curve: Vector Correlation")
    plt.xlabel("Probe Index")
    plt.ylabel("Dot Product Value")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'calibration-{lbl}.png')
    plt.show()

def plot_binned_kingston_constant(lbl, v_ideal, v_hw, v_fitted):
    # 1. Sort by theoretical magnitude
    sort_idx = np.argsort(v_ideal)
    v_ideal_s = v_ideal[sort_idx]
    v_hw_s = v_hw[sort_idx]
    v_fit_s = v_fitted[sort_idx]

    # 2. Binning (10 groups of 10)
    # This washes out the "shot noise" to reveal the underlying physics
    v_ideal_binned = np.mean(v_ideal_s.reshape(-1, 10), axis=1)
    v_hw_binned = np.mean(v_hw_s.reshape(-1, 10), axis=1)
    v_fit_binned = np.mean(v_fit_s.reshape(-1, 10), axis=1)
    
    x = np.arange(10)
    plt.figure(figsize=(10, 6))
    
    plt.plot(x, v_ideal_binned, 'o--', label='Ideal (Theory)', color='green', alpha=0.3)
    plt.plot(x, v_hw_binned, 'D-', label='Real HW (Binned Kingston)', color='red', linewidth=2)
    plt.plot(x, v_fit_binned, 's-', label='Calibrated Sim (Binned)', color='blue', linewidth=2)

    plt.title("The Kingston Constant: Binned Trend Analysis", fontsize=14)
    plt.xlabel("Probe Bins (10 probes per bin)", fontsize=12)
    plt.ylabel("Average Dot Product Value", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.savefig(f'calibration-binned-{lbl}.png')
    plt.show()
    
    # Calculate the "Clean" Correlation
    binned_corr = np.corrcoef(v_hw_binned, v_fit_binned)[0, 1]
    print(f"Binned Calibration Fidelity (R^2): {binned_corr:.4f}")

def analyze_resilience(v_sim, v_hw, num_images=8, weights_per_image=64):
    # Reshape the flat 512 results back into the (8, 64) subspace
    sim_grid = v_sim.reshape(num_images, weights_per_image)
    hw_grid = v_hw.reshape(num_images, weights_per_image)
    
    spearman_scores = []
    winner_match_count = 0
    
    print("\n--- Hadamard Resilience Law Verification ---")
    for i in range(num_images):
        # 1. Calculate Rank Correlation for this image's activations
        rho, _ = spearmanr(sim_grid[i], hw_grid[i])
        spearman_scores.append(rho)
        
        # 2. Check if the 'Winner' (Argmax) is the same
        sim_winner = np.argmax(sim_grid[i])
        hw_winner = np.argmax(hw_grid[i])
        if sim_winner == hw_winner:
            winner_match_count += 1
            
        print(f"Image {i}: Spearman Rho = {rho:.4f} | Winner Match: {sim_winner == hw_winner}")

    avg_rho = np.mean(spearman_scores)
    print(f"-------------------------------------------")
    print(f"Average Rank Resilience (Spearman): {avg_rho:.4f}")
    print(f"Argmax Stability: {winner_match_count}/{num_images} images preserved the winner.")

# Run it on your loaded results
#analyze_hardware_resilience(v_sim[:100], v_hw[:100])
def analyze_hardware_resilience(v_sim, v_hw, save=True, fname=f'hardware_resilience_proof.png'):
    # 1. Sign Fidelity (The Decision Boundary Proof)
    # This proves the 'winner' stays the winner at the most basic level
    sign_correct = np.sign(v_sim) == np.sign(v_hw)
    sign_accuracy = np.mean(sign_correct) * 100
    
    # 2. Rank Correlation (The 'Resilience Law' Metric)
    # This proves the trend survives the 94% signal collapse
    rho, p_val = spearmanr(v_sim, v_hw)
    
    # 3. Precision Correlation (The 'Kingston Constant' Metric)
    # This will likely be low, proving that noise destroyed magnitude but not rank
    r_pearson, _ = pearsonr(v_sim, v_hw)
    
    """ No good for this scenario
    # =========================================================================
    # 5. TWO-SAMPLE KOLMOGOROV-SMIRNOV TEST (Distribution Shape Proof)
    # Proves the structural distributions match after removing the magnitude scale difference.
    # Null Hypothesis (H0): Both vectors come from the same distribution shape.
    # Target: High p-value (> 0.05), meaning we FAIL to reject H0 (they match!).
    # =========================================================================
    v_sim_norm = (v_sim - np.mean(v_sim)) / (np.std(v_sim) + 1e-9)
    v_hw_norm = (v_hw - np.mean(v_hw)) / (np.std(v_hw) + 1e-9)
    ks_stat, ks_p = ks_2samp(v_sim_norm, v_hw_norm)
    """
    """
    # =========================================================================
    # 5. RESIDUAL NORMALITY TEST (Replaces Two-Sample KS Test)
    # Proves that the difference between Sim and HW is just white noise.
    # Null Hypothesis (H0): Residuals are normally distributed (pure random noise).
    # =========================================================================
    # 1. Scale HW to match Sim's amplitude range for a fair residual check
    slope = np.cov(v_sim, v_hw)[0, 1] / (np.var(v_hw) + 1e-9)
    v_hw_scaled = v_hw * slope

    # 2. Calculate residuals (the leftover noise)
    residuals = v_sim - v_hw_scaled

    # 3. Run Shapiro-Wilk test for normality
    _, residual_p = shapiro(residuals)
    
    # =========================================================================
    # 6. CHI-SQUARED TEST FOR QUADRANT ALIGNMENT (Decision Logic Proof)
    # Proves quadrant distributions match the ideal stochastic twin baseline.
    # =========================================================================
    # Count observed points in each quadrant for Hardware
    hw_q1 = np.sum((v_sim > 0) & (v_hw > 0))  # True Positive
    hw_q2 = np.sum((v_sim < 0) & (v_hw > 0))  # False Positive
    hw_q3 = np.sum((v_sim < 0) & (v_hw < 0))  # True Negative
    hw_q4 = np.sum((v_sim > 0) & (v_hw < 0))  # False Negative
    f_obs = np.array([hw_q1, hw_q2, hw_q3, hw_q4], dtype=float)
    
    # 1. Define the baseline theoretical target probabilities
    # (Matches your paper's target 95% Sign Preservation: Q1+Q3=95%, Q2+Q4=5%)
    target_probabilities = np.array([0.475, 0.025, 0.475, 0.025])
    
    # 2. Scale probabilities to match the total observed counts exactly
    total_observed_points = np.sum(f_obs)
    f_exp = target_probabilities * total_observed_points
    
    # 3. Handle zero bins safely by adding a tiny epsilon and re-normalizing 
    # to maintain strict, identical totals across both arrays
    epsilon = 1e-6
    f_obs += epsilon
    f_exp += epsilon
    f_exp = f_exp * (np.sum(f_obs) / np.sum(f_exp))
    
    # 4. Compute test without triggering the ValueError
    chi_stat, chi_p = chisquare(f_obs, f_exp=f_exp)
    """
    # --- PRINT EXTENDED RESULTS ---
    print("\n--- Physical Hardware Analysis (100 Probes) ---")
    print(f"Sign Preservation (Decision Stability): {sign_accuracy:.2f}%")
    print(f"Rank Preservation (Spearman Rho):      {rho:.4f}")
    print(f"Numerical Precision (Pearson R):       {r_pearson:.4f}")
    print(f"-----------------------------------------------")
    """
    print("-------- Statistical Alignment Tests ---")
    #print(f"KS Test p-value (Shape Match):         {ks_p:.4f}  (Target: >0.05)")
    print(f"Shapiro Residual p-value (Shape Match): {residual_p:.4f}  (Target: >0.05)")
    print(f"Chi2 Test p-value (Quadrant Match):     {chi_p:.4f}  (Target: >0.05)")
    print(f"-----------------------------------------------")
    """
    # 4. Resilience Plot (The 'Smoking Gun' for your paper)
    #plt.figure(figsize=(8, 8))
    plt.scatter(v_sim, v_hw, color='red', alpha=0.6, label='QPU Measurements')
    
    # Add quadrant lines
    plt.axhline(0, color='black', linewidth=1, alpha=0.5)
    plt.axvline(0, color='black', linewidth=1, alpha=0.5)
    
    plt.title("Hadamard Resilience: Sign & Rank Stability", fontsize=14)
    plt.xlabel("Ideal Dot Product (Simulation)", fontsize=12)
    plt.ylabel("Measured Dot Product (QPU)", fontsize=12)
    plt.grid(True, alpha=0.2)
    
    # Highlighting the 'Correct' Quadrants
    plt.fill_between([min(v_sim), 0], [min(v_hw), min(v_hw)], [0, 0], color='green', alpha=0.05)
    plt.fill_between([0, max(v_sim)], [0, 0], [max(v_hw), max(v_hw)], color='green', alpha=0.05)
    
    # --- YOUR EXISTING PLOTTING CODE ---
    # (Keep your existing plt code here, just add the new p-values to the text box)
    # plt.text(0.05, 0.85, f'KS Shape p-val: {ks_p:.3f}', transform=plt.gca().transAxes)
    
    plt.text(0.05, 0.95, f'Sign Fidelity: {sign_accuracy:.1f}%', transform=plt.gca().transAxes)
    plt.text(0.05, 0.90, f'Spearman Rho: {rho:.3f}', transform=plt.gca().transAxes)
    if save:
        print (f'[ANALYSIS] Saving graph to {fname}')
        plt.savefig(fname)
    else :
        plt.show()
    