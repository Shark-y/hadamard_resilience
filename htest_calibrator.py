import sys, os, time
sys.path.insert(0, "../../lib")
sys.path.insert(1, "../hdot")
import numpy as np
import htest_sampler as sampler
import hw_tools as hw
from scipy.optimize import minimize, minimize_scalar
import matplotlib.pyplot as plt
import json
import zipfile
from qiskit_ibm_runtime import RuntimeDecoder
from scipy.stats import spearmanr, pearsonr, ks_2samp, chisquare, shapiro
from qiskit import transpile

"""
Here is the step-by-step workflow for Option 3:
## 1. Create the "Probes"
Don't use random vectors—use real slices from your MNIST data and trained weights. This ensures you are testing the hardware on the actual signal levels the NN sees.

# Select 100 random pairs from your actual test dataindices = np.random.choice(len(A), 100)probe_A = A[indices] # The 'Weights' probe_B = B[:, indices].T # The 'Features' (matching dimensions)
# Save these to a file to ensure your simulator uses the EXACT same inputs
np.savez("hw_probes.npz", A=probe_A, B=probe_B)

## 2. The QPU Experiment
Run the Hadamard test for these 100 pairs on the hardware.

* Result: You get a list of 100 "Raw Hardware" inner products ($C_{hw}$).

## 3. The Calibration (The "Magic" Step)
Run your simulator on the same 100 pairs. You now have a Curve Fitting problem. You want to find the noise_level and readout_error that minimize the difference between your sim and the real hardware.
"""

"""
## 1. The Strategy: "The Sorted Probe Experiment"
Instead of separate experiments, run one batch of 100 probes specifically chosen to cover the full spectrum of your classifier's "confidence."

* 50 "Easy" Probes: High magnitude results (very positive or very negative). These confirm the Kingston Constant (signal shrinkage).
* 50 "Hard" Probes: Values very close to zero. These test Rank Preservation (the decision boundary).

## 2. How to Modify Your Selection Logic
Modify your calibration_save to sort by magnitude. This ensures your Fig. 2 (the Trend Analysis) has a perfect "diagonal" of difficulty.
"""
def save_targeted_probes(X_test, W_hidden, size_limit=512, folder='.', fname="hw_probes.npz"):
    # W_hidden is (256, 128)
    # X_test is (10000, 256)
    
    # 1. Target 8 specific images (N=8)
    # Strategy: Find images where the network's prediction margin is small
    all_logits = np.dot(X_test, W_hidden[:, :10]) # Look at output layer logic if possible
    margins = np.sort(all_logits, axis=1)
    confidence = margins[:, -1] - margins[:, -2]
    hard_indices = np.argsort(confidence)[:8] # Top 8 "hardest" images
    
    # 2. Target 64 specific weight vectors (M=64)
    # We take the first 64 columns of the hidden layer weights
    
    probe_X = X_test[hard_indices]  # (8, 256)
    probe_W = W_hidden[:, :64]      # (256, 64)
    
    # 3. Save for your existing memoization script
    # This will result in 8 * 64 = 512 Hadamard Test circuits
    name = f'{folder}/{fname}'
    np.savez(name, X=probe_X, W=probe_W)
    
    print(f"[CAL] Created TARGETED Subspace: X: {probe_X.shape} W:{probe_W.shape} to {name}")
    return probe_X, probe_W

# Save 100 random calibration probes (vectors) , W = trained
def save_calibration_probes(X, W, size=100, folder='.', fname="hw_probes.npz"):
    # X is (60000, 256)
    indices = np.random.choice(X.shape[0], size, replace=False)
    probe_X = X[indices]  # (100, 256)
    
    # W is likely (128, 256). Transpose it so features are the rows
    # so that B.shape[0] in your prep script is 256.
    probe_W = W.T  # (256, 128)
    
    name = f'{folder}/{fname}'
    np.savez(name, X=probe_X, W=probe_W)
    print(f'[CAL] Saved {size} RANDOM Calibration probes. X:{probe_X.shape}, W:{probe_W.shape} to {name}')
    return probe_X, probe_W
   
def load_calibration_probes(folder='.', fname="hw_probes.npz"): 
    # Load them back
    name = f'{folder}/{fname}'
    loaded_data = np.load(name)
    X = loaded_data['X']
    W = loaded_data['W']
    
    # CRITICAL CHECK:
    if X.shape[1] != W.shape[0]:
        print(f"[CAL] WARNING: Dimension mismatch! X features ({X.shape[1]}) != W rows ({W.shape[0]}). Will transpose W.")
        # You might need to transpose W here if you didn't do it in save_calibration_probes
        W = W.T 
    
    print(f'[CAL] Loaded calibration data from {name}. Shapes X:{X.shape} W: {W.shape}')  
    return X, W
    
def save_persistent_probes(buffer, folder='.', base_filename="htest_probes"):
    from qiskit import qpy
    import json
    """
    Saves a list of {'qc': QuantumCircuit, 'normalization-factor': float}
    """
    circuits = [item['qc'] for item in buffer]
    factors = [float(item['normalization-factor']) for item in buffer]

    # 1. Save the Quantum Circuits using QPY (Binary)
    name = f'{folder}/{base_filename}'
    with open(f"{name}.qpy", "wb") as f:
        qpy.dump(circuits, f)

    # 2. Save the Normalization Factors (JSON)
    with open(f"{name}_factors.json", "w") as f:
        json.dump(factors, f)

    print(f"Successfully 'baked' {len(buffer)} probes to {name}.")
    
def load_persistent_probes(folder='.', base_filename="htest_probes"):
    from qiskit import qpy
    import json
    """
    Loads and reconstructs the buffer list.
    """
    # 1. Load the Circuits
    with open(f"{folder}/{base_filename}.qpy", "rb") as f:
        circuits = qpy.load(f)

    # 2. Load the Factors
    with open(f"{folder}/{base_filename}_factors.json", "r") as f:
        factors = json.load(f)

    # 3. Reconstruct the dictionary list
    buffer = []
    for qc, factor in zip(circuits, factors):
        buffer.append({
            'qc': qc,
            'normalization-factor': factor
        })

    print(f"Loaded {len(buffer)} persistent probes from base {folder}/{base_filename}.")
    return buffer
    
def calibration_save(X_train, W1, num_probes=100, folder='.', fname='hw_probes.npz', mode='random') :
    # This saves 100 random calibration probes
    name = f'{mode}_{fname}'
    
    if mode == 'random':
        X, W = save_calibration_probes(X_train, W1, size=1, folder=folder, fname=name)
    else:
        X, W = save_targeted_probes (X_train, W1, folder=folder, fname=name)
    
    # CRITICAL CHECK:
    if X.shape[1] != W.shape[0]:
        print(f"[CAL] ERROR: Dimension mismatch! X features ({X.shape[1]}) != W rows ({W.shape[0]})")
        # You might need to transpose W here if you didn't do it in save_calibration_probes
        W = W.T 
    
    # This takes a long time 20s+
    import htest_prep
    print (f'[CAL] Preping circuits for shapes X:{X.shape} W:{W.shape}')
    buffer, e0 = htest_prep.dot_2D_prep_memoization(X, W)
    print (f'[CAL] Prep Buffer size: {len(buffer)} elapsed: {e0:.2f}s')

    # Slice the first 100 circuits for calibration
    calibration_buffer = buffer[:num_probes] 
    base_filename      = f"{mode}_htest_probes"
    save_persistent_probes(calibration_buffer, folder=folder, base_filename=base_filename)
    
    return 

def get_circuits (calibration_buffer):
    circs = []
    for item in calibration_buffer:
        circs.append(item['qc'])
    return circs
    
def calibration_prepare(num_probes=100, folder='.', shots=16384,  mode='random'): # qpu='least_busy',
    # Default size = 100 'qc', 'normalization-factor'
    base_filename       = f'{mode}_htest_probes'
    full_buffer         = load_persistent_probes(folder=folder, base_filename=base_filename)
    calibration_buffer  = full_buffer[:num_probes] 
    circs               = []
    for item in calibration_buffer:
        circs.append(item['qc'])
    
    print(f'[CAL] Loaded Persistent probes buffer of size {len(calibration_buffer)} Circuits:{len(circs)} Folder: {folder}')
    
    # Load X, W datapoints - For Analytical Sim
    X, W = load_calibration_probes(folder, fname=f'{mode}_hw_probes.npz')
    """
    # CRITICAL CHECK:
    if X.shape[1] != W.shape[0]:
        print(f"[CAL] ERROR: Dimension mismatch! X features ({X.shape[1]}) != W rows ({W.shape[0]})")
        # You might need to transpose W here if you didn't do it in save_calibration_probes
        W = W.T 
        
    print(f'[CAL] Loaded probes of Shape X:{X.shape}, W:{W.shape}')
    """
    # Classic numpy
    t0      = time.perf_counter_ns()
    v_np    = np.dot(X,W).flatten()[:num_probes]
    e0      = time.perf_counter_ns() - t0
    
    # Simulated ideal (via Sampler)
    sampler.set_global_options(shots=shots)
    print (f'[CAL] {sampler.version()}')
    
    t0      = time.perf_counter_ns()
    v_sim   = sampler.dot_2D_vectorized(X, W).flatten()[:num_probes]
    e1      = time.perf_counter_ns() - t0
    
    print (f'[CAL] Performance Numpy: {e0/1e6:.4f}ms Sampler: {e1/1e6:.4f}ms')
    return v_np, v_sim, calibration_buffer, X, W 
    

def process_hw_results(job_result, buffer):
    """
    job_result: A PrimitiveResult object from Sampler V2
    buffer: Your loaded persistent probe list
    
    # Usage after job completes:
    # job = service.job("d7t1fqa...")
    # result = job.result()
    # hw_vector = process_hw_results(result, buffer1)

    # To get counts for a particular pub result, use
    #
    # pub_result = job_result[<idx>].data.<classical register>.get_counts()
    #
    # where <idx> is the index of the pub and <classical register> is the name of the classical register.
    # You can use circuit.cregs to find the name of the classical registers.   
    """
    hw_dot_products = []
    
    # In Sampler V2, results are stored in 'pubs' (one per circuit)
    for i, pub_result in enumerate(job_result):
        # 1. Access the BitArray for the classical register
        # Note: 'c0', 'c1', etc. are the register names in your circuits
        # In your printout, they are named 'c0', 'c1', 'c2'
        reg_name = f"c{i}" 
        bit_array = pub_result.data[reg_name]
        
        # 2. Get the counts from the BitArray
        counts = bit_array.get_counts()
        
        # 3. Calculate probability of measuring 0
        shots = bit_array.num_shots
        p0 = counts.get('0', 0) / shots
        
        # 4. Standard Hadamard math: 2*p0 - 1
        expectation_val = (2 * p0) - 1
        
        # 5. Scale by your normalization factor
        final_dot = expectation_val * buffer[i]['normalization-factor']
        
        hw_dot_products.append(final_dot)
        
    return np.array(hw_dot_products)

"""
# Execution
true_noise, true_readout = calibrate_noise_model(v2, hw_vector)
print(f"Calibration Complete! Use these in your Sim:")
print(f"Noise Level: {true_noise:.4f} | Readout Error: {true_readout:.4f}")
"""
def calibrate_noise_model(v_ideal, v_hw):
    """
    Fits the analytical simulator parameters to real hardware data.
    v_ideal: Results from your sampler.dot_2D_vectorized()
    v_hw: Results from your process_hw_results()
    """
    def objective(params):
        noise_level, readout_error = params
        # Simplified linear noise model for the expectation value <Z>
        # <Z>_noisy = <Z>_ideal * (1 - noise_level - 2 * readout_error)
        #v_sim = v_ideal * (1 - noise_level - 2 * readout_error)
        
        # UPDATED: Physically accurate multiplicative noise model
        # <Z>_noisy = <Z>_ideal * (1 - noise_level) * (1 - 2 * readout_error)
        v_sim = v_ideal * (1 - noise_level) * (1 - 2 * readout_error)        
        return np.mean((v_sim - v_hw)**2)

    # Initial guess: 20% gate noise, 5% readout error
    res = minimize(objective, [0.2, 0.05], bounds=[(0, 1), (0, 0.5)])
    return res.x[0], res.x[1]

def calibrate_noise_model_fixed_readout(v_ideal, v_hw, fixed_epsilon=0.03):
    """
    Fits only the gate noise parameter by fixing readout error to a realistic HW spec.
    To extract meaningful parameters from a nearly-dead signal, We can do this by fixing your readout error to a known hardware constant so the optimizer only has to solve for gate noise.
    According to IBM's standard specifications for Eagle-generation processors like ibm_kingston, the average readout assignment error ($\\epsilon$) typically sits around $0.02$ to $0.05$ (2% to 5%).
    """
    def objective(noise_level):
        # Readout error is fixed, only noise_level (lambda) varies
        v_sim = v_ideal * (1 - noise_level) * (1 - 2 * fixed_epsilon)
        return np.mean((v_sim - v_hw)**2)

    # Use a 1D scalar minimizer since we only have one variable now
    res = minimize_scalar(objective, bounds=(0, 1), method='bounded')
    
    fitted_lambda = res.x
    print(f"Fixed Readout Error (epsilon): {fixed_epsilon:.4f}")
    print(f"Fitted Gate Noise (lambda):    {fitted_lambda:.4f}")
    
    return fitted_lambda, fixed_epsilon
    
def get_results_from_zip(zip_path, json_filename, buffer):
    with zipfile.ZipFile(zip_path, 'r') as z:
        with z.open(json_filename) as f:
            raw_data = f.read().decode('utf-8')
    return get_results_from_json(raw_data, buffer)
    
# Extract result from IBM Jb zip - Usage
# --- EXECUTION ---
#json_file = "job-d7t3di2udops7397gb7g-result.json"
# hw_vector = extract_dot_products_from_local_json(json_file, calibration_buffer)
def get_results_from_json(raw_data, buffer):
    """
    Parses the local result.json file without connecting to IBM.
    buffer: Circuit data containing normalization factors
    """
    # 1. Read the raw text from your specific file
    #with open(json_path, 'r') as f:
    #    raw_data = f.read()
    
    # 2. Use RuntimeDecoder to reconstruct the PrimitiveResult
    decoder = RuntimeDecoder()
    job_result = decoder.decode(raw_data)

    hw_dot_products = []

    # 3. Iterate through the results
    for i, pub_result in enumerate(job_result):
        # Dynamically find the register name (usually c0, c1, etc.)
        # If f'c{i}' doesn't work, we grab the first available register key
        reg_name = f'c{i}'
        if reg_name not in pub_result.data:
             reg_name = list(pub_result.data.keys())[0]

        bit_array = pub_result.data[reg_name]
        counts = bit_array.get_counts()
        shots = bit_array.num_shots
        
        # Calculate P(0) and the expectation value
        p0 = counts.get('0', 0) / shots
        expectation_val = (2 * p0) - 1
        
        # Apply the scaling factor from your baked buffer
        final_dot = expectation_val * buffer[i]['normalization-factor']
        hw_dot_products.append(final_dot)

    return np.array(hw_dot_products)

def analyze_hardware_resilience(v_sim, v_hw):
    import analysis
    analysis.analyze_hardware_resilience(v_sim, v_hw) 

# Get the CNOT count, HW depth of a QC
# Basis gates: basis_gates=['cx', 'id', 'rz', 'sx', 'x']
def get_CNOT_count (qc, basis_gates=['cx', 'id', 'rz', 'sx', 'x']):
    transpiled_qc = transpile(qc, basis_gates=basis_gates)
    ops = transpiled_qc.count_ops()
    return ops.get('cx', 0), transpiled_qc.depth()

"""    
# Main - Deprecated Use the experiment files intead
if __name__ == "__main__":
    folder      = 'calibration/mnist-trained'
    #folder      = 'calibration/mnist-untrained'
    #num_probes  = 100 # Random
    num_probes  = 512 # targeted
    shots       = 16384
    qpu         = 'ibm_kingston' #'least_busy'
    mode        = 'targeted' # 'random'
    # Run calibration
    calibration_execute(num_probes, folder, shots=shots, qpu=qpu, mode=mode)  
"""    
    
    
