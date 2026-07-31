import numpy as np
import sys, time
import util

"""
A Hadamard test Analytical simulator for speed
    Qiskit/AER/Statevector are just too slow.
    
-- 3x Faster than htest_sampler_gpu for small datasets
NumPy    ip=0.011361 t1=0.0000051s
Sampler  ip=0.008667 t1=0.0000777s Ratio (Sampler/Np): 15
Stavevec ip=0.009155 t2=1.0687364s Ratio (SV/Sampler): 13754.65

MNIST CPU (htest_sampler)
Train time: 58.174s Total Circuits: 82800000
Eval on Test. Accuracy: 0.952 time:0.430s

MNIST GPU (htest_sampler_gpu)
Train time: 55.633s Total Circuits: 82800000
Eval on Test. Accuracy: 0.954 time:0.471s
"""

# For simulation (private)
__dot_sim_shots = 16384
__dot_log_level = 0
__noise_level   = 0.0
__readout_error = 0.0

def version ():
    return f'Quantum Analytical Sampler Shots:{__dot_sim_shots} Gate noise:{__noise_level} Readout error:{__readout_error}'

def set_global_options (shots=16384, device='CPU', simtype='sv-evolve', backend=None, optimization_level='buffer', log_level=0, noise_level=0.0, readout_error=0.0) :
    global __dot_sim_shots 
    global __dot_log_level
    global __noise_level   
    global __readout_error 
    __dot_sim_shots = shots
    __dot_log_level = log_level
    __noise_level   = noise_level
    __readout_error = readout_error
    return

"""
HT Probabilistic sampler simulator using the underlying statistical physics of the circuit.

The mathematical core of the Hadamard test (calculating the real part) is $P(0) = \frac{1}{2}(1 + \text{Re}\langle\psi|U|\psi\rangle)$.

* np.dot(vec_a, vec_b) represents $\langle\psi|U|\psi\rangle$ if vec_a is $\langle\psi|$ and vec_b is the result of $U|\psi\rangle$.
* It calculates $p_0$ using a Binomial distribution to mimick the behavior of a real quantum processor (sampling noise) without the exponential memory cost of a full simulation.

## Assumption: State Normalization
vec_a and vec_b are normalized quantum states ($\|v\|=1$).

## Optimizations

   1. Vectorized Sampling: Avoid loops by using np.random.binomial with a vector of probabilities.
   2. Explicit Normalization: Add a safety check to ensure unit vectors.
   3. Imaginary Part Support: TODO add a second sampler for the imaginary part using $p_0 = \frac{1}{2}(1 + \text{Im}\langle\psi|U|\psi\rangle)$.
"""

# 1D Hadamard Test (Inner product) vec_a, vec_b Must be L2 normalized
def htest_sampler(vec_a, vec_b) : #, noise_level=0.0, readout_error=0.0):
    shots           = __dot_sim_shots
    noise_level     = __noise_level
    readout_error   = __readout_error
    
    # 1. Compute  Dot Product
    dot_val = np.dot(vec_a, vec_b)
    
    # 2. Ideal Probability
    p0_ideal = 0.5 * (1 + dot_val)
    
    # 3. Apply Gate Noise (Depolarizing)
    # Contracts signal toward 0.5
    p0_gate_noisy = (1 - noise_level) * p0_ideal + (noise_level * 0.5)
    
    # 4. Apply Readout Noise (Symmetric)
    p0_hw = (p0_gate_noisy * (1 - readout_error)) + ((1 - p0_gate_noisy) * readout_error)
    
    # 5. Direct count sampling
    p0_hw = np.clip(p0_hw, 0, 1)
    n0 = np.random.binomial(n=shots, p=p0_hw)
    n1 = shots - n0
    
    # Return counts and the original norms (needed to rescale later)
    return {"0": int(n0), "1": int(n1)}

def dot (a, b, eval_cplex_part = False, sim=False, debug=False):
    """ Dot product for a 1-D or 2-D numpy arrays """
    if a.ndim != b.ndim :
        raise ValueError(f'Dimensions must match {a.shape} != {b.shape}')
        
    if a.ndim == 1 :
        n1  = np.linalg.norm(a)
        n2  = np.linalg.norm(b)
        return inner_1D (a/n1, b/n2, eval_cplex_part) * n1 * n2
    else : 
        return dot_2D (a, b, eval_cplex_part) 
    
def inner_1D (v1, v2, eval_cplex_part = False ) : 
    """ Inner product of 2 1D vectors (v1, v2) L2 normalized """
    # arrays must be power 2
    v1 = util.validate(v1)
    v2 = util.validate(v2)
    return inner_1D_block (v1, v2) 

def inner_1D_block (a, b):
    """ HT inner product: a,b must be L2 normalized """
    shots   = __dot_sim_shots
    counts  = htest_sampler(a, b) 
    
    # Get probabilities
    prob_0 = counts["0"] / shots
    prob_1 = counts["1"] / shots
    
    return prob_0 - prob_1

def dot_2D (A, B, eval_cplex_part=False): 
    return dot_2D_vectorized (A, B)

"""
See Lab/noise_depol for info on the effects of the noise level.
"""
# noise_level, readout_error [0.0 to 1.0]
def dot_2D_vectorized (A, B): #, noise_level=0.0, readout_error=0.0) : 
    shots           = __dot_sim_shots
    noise_level     = __noise_level
    readout_error   = __readout_error
    
    # 1. Standard Matrix Multiplication (High performance BLAS)
    # This gives us Re(<psi|U|psi>) for every pair simultaneously
    dot_products = A @ B 
    
    # 2. Get Norms for the "Quantum State" scaling
    # We need these because the Hadamard test logic applies to normalized states
    norms_A = np.linalg.norm(A, axis=1, keepdims=True)    # Row norms
    norms_B = np.linalg.norm(B, axis=0, keepdims=True)    # Col norms
    total_norm_scale = norms_A @ norms_B                  # Matrix of Nr * Nc
    
    # 3. Calculate p0 for the entire matrix
    # Normalize the dot products to the [-1, 1] range for probability calculation
    # We use np.divide to handle potential zeros safely
    normalized_dots = np.divide(dot_products, total_norm_scale, 
                                out=np.zeros_like(dot_products), 
                                where=total_norm_scale!=0)
    
    p0 = 0.5 * (1 + np.real(normalized_dots))

    # Apply Depolarizing Noise (Gate noise)
    # This formula mixes the true probability with a 50/50 coin flip
    # p_noisy = (1 - lambda) * p_ideal + lambda * 0.5
    p0_gate_noisy = (1 - noise_level) * p0 + (noise_level * 0.5)

    # 4. Batch Sampling (The magic step)
    # --- [NEW: Readout Error Modeling] ---
    p_read_0_given_0 = 1.0 - readout_error
    p_read_0_given_1 = readout_error # Simplified symmetric error

    p0_hardware = (p0_gate_noisy * p_read_0_given_0) + ((1 - p0_gate_noisy) * p_read_0_given_1)

    # np.random.binomial can take a MATRIX of probabilities
    n0 = np.random.binomial(n=shots, p=np.clip(p0_hardware, 0, 1))
    
    # 5. Reconstruct the expectation value (prob_0 - prob_1)
    # Since prob_0 + prob_1 = 1, then (p0 - p1) is equivalent to (2 * p0 - 1)
    expectation = (2 * (n0 / shots)) - 1
    
    # 6. Re-scale by norms to get the final "Linear Layer" result
    return expectation * total_norm_scale

"""
To model the "Coherence Gap" (that sudden collapse at high $N$) in the analytical simulator, a penalty must be introduced that scales with the circuit depth.
In current code, noise_level ($\lambda$) is a constant that doesn't care if $N=16$ or $N=256$. On real hardware a larger $N$ means more qubits and more CNOTs, which leads to accumulated phase drift.
This is a modified version with a coherence_limit parameter and a depth_penalty calculation that implements the "Coherence Wall".
"""
def dot_2D_vectorized_resilient(A, B, coherence_limit=128): 
    shots           = __dot_sim_shots
    noise_level     = __noise_level   # Standard Depolarizing (gate noise)
    readout_error   = __readout_error # Measurement noise
    
    # 1. Standard Matrix Multiplication
    dot_products = A @ B 
    
    # 2. Get Norms & Feature Depth (N)
    norms_A = np.linalg.norm(A, axis=1, keepdims=True)
    norms_B = np.linalg.norm(B, axis=0, keepdims=True)
    total_norm_scale = norms_A @ norms_B
    
    # Feature Depth N is the dimensionality of the vectors
    N = A.shape[1] 
    
    # 3. Calculate p0
    normalized_dots = np.divide(dot_products, total_norm_scale, 
                                out=np.zeros_like(dot_products), 
                                where=total_norm_scale!=0)
    
    # --- [NEW: Coherent Depth Penalty] ---
    # This models the "Coherence Gap" (Delta rho ≈ 0.91).
    # As N approaches the coherence_limit, the signal starts to rotate/scramble.
    # We use an exponential decay to model the 'Coherence Wall'.
    depth_factor = np.exp(-(N / coherence_limit)**2)
    
    # Apply depth factor to the dot product before probability calculation
    # This simulates the phase scrambling found in Experiment #2
    p0 = 0.5 * (1 + (np.real(normalized_dots) * depth_factor))

    # 4. Apply Depolarizing Noise (The "Kingston Constant" lambda)
    p0_gate_noisy = (1 - noise_level) * p0 + (noise_level * 0.5)

    # 5. Readout Error Modeling
    p_read_0_given_0 = 1.0 - readout_error
    p_read_0_given_1 = readout_error
    p0_hardware = (p0_gate_noisy * p_read_0_given_0) + ((1 - p0_gate_noisy) * p_read_0_given_1)

    # 6. Batch Sampling
    n0 = np.random.binomial(n=shots, p=np.clip(p0_hardware, 0, 1))
    
    # 7. Reconstruct & Re-scale
    expectation = (2 * (n0 / shots)) - 1
    return expectation * total_norm_scale

def mitigate_readout_error(p_raw, error_rate=0.05):
    """
    Applies Matrix Inversion Mitigation for symmetric readout error.
    p_raw: The noisy probability measured from hardware.
    error_rate: The probability of a 0 flipping to 1 (or vice versa).
    """
    # Formula derived from: p_raw = p_ideal(1-e) + (1-p_ideal)e
    # Solving for p_ideal:
    p_mitigated = (p_raw - error_rate) / (1 - 2 * error_rate)
    
    # Ensure probabilities stay within physical bounds [0, 1]
    return np.clip(p_mitigated, 0, 1)

"""
## When to use this?

* In Classifiers: No need to do this for a standard classifier. Since using ArgMax, dividing the whole matrix by a constant doesn't change which number is the biggest.
* In Regression: If trying to predict a specific value (like a stock price or physical coordinate), being off by 40% because of noise is a failure.
"""
def matrix_denoise(C_noisy, noise_level, readout_error):
    # 1. First, account for the scaling loss from depolarizing noise
    C_corrected = C_noisy / (1 - noise_level)
    
    # 2. Account for the readout squeeze (1 - 2*e)
    # (Note: This is only needed if you didn't mitigate INSIDE the dot_2D function)
    C_fully_corrected = C_corrected / (1 - 2 * readout_error)
    
    return C_fully_corrected
