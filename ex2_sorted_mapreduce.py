import sys
sys.path.append('lib')

import htest_calibrator as cal
import numpy as np
import htest_sampler as sampler
import htest_sampler as sampler
import time, pickle
from qiskit import qpy
import json, ast
import hw_tools as hw
import qiskit.quantum_info as qi

"""
MapReduce Probe experiment
    Goal: Show the HT resilience effect is real in HW.
"""

#-------------------
def simulate_svs (circs, shots=16384, device='statevector', qubits=[0]):
    """
    Returns: Probabilities for each Hadamard test block
    """
    # Simulate an array of HT circuits using SV evolution
    all_probs = []
    for qc in circs:
        sv      = qi.Statevector(qc.remove_final_measurements(inplace=False)) #, method=device)
        
        # Deterministic (ideal - exact)
        if shots == 0 :
            probs   = sv.probabilities(qubits)
        else:
            # Probabilistic noiseless, missing keys possible
            s_counts = sv.sample_counts(shots, qubits)
            P0 = s_counts['0']/shots if '0' in s_counts else 0
            P1 = s_counts['1']/shots if '1' in s_counts else 0
            probs = {0: P0 , 1: P1}
            
        all_probs.append({0: probs[0], 1: probs[1]})
    return all_probs

def prep_inner_1D (v1, v2, eval_cplex_part = False, measure=True, sim=False):
    """ Inner product of 2 1D vectors (v1, v2) L2 normalized """
    # arrays must be power 2
    v1 = util.validate(v1)
    v2 = util.validate(v2)
    return inner_1D_block (v1, v2, eval_cplex_part, measure, sim)

# Total complexity: O(N) ->  O(N) prep-v1, O(N) prep-v2, O(N) controlled gate conversion, O(1) ancilla
# $$\text{Total Complexity} = O(N) \text{ (prep } v1) + O(N) \text{ (prep } v2) + O(N) \text{ (controlled gate conversion)} + O(1) \text{ (ancilla gates)}$$ $$\text{Total Complexity} = O(N)$$     
def inner_1D_block (v1, v2, eval_cplex_part = False, measure=True, sim=False):
    """
    Quantum Circuit (Hadamard Test) for the Inner product (v1, v2) usng log2(v-size) qubits 
    Set eval_cplex_part = True if you want the complex part (2nd run required)
    """
    nqubits  = int(np.log2(len(v1)))
    circ_psi = prepare_state(nqubits, v1)   # O(N)
    circ_phi = prepare_state(nqubits, v2)   # O(N)

    # Build the operator U (the composition of Uφ† Uψ shown in the circuit diagrams above):
    # Append it to the existing psi circuit, then extract it - O(N)
    U_phi_dagger    = circ_phi.to_instruction(label = "U_phi^dagger").inverse()

    U_circ          = circ_psi.copy()
    U_circ.compose(U_phi_dagger, inplace=True)  # O(N)

    # Then create a controlled gate out of it - O(N)
    U_controlled_gate = (U_circ.to_gate(label = "U")).control(1)

    # Constant O(1)
    anc = QuantumRegister(1, 'ancilla')
    q   = QuantumRegister(nqubits, 'qubit')
    
    if measure :
        h_test = QuantumCircuit(anc, q, ClassicalRegister(1))
    else :
        h_test = QuantumCircuit(anc, q)
        
    definition  = [anc[0]] + [q[index] for index in range(nqubits)]

    h_test.h(anc[0])
    
    if eval_cplex_part:
        h_test.sdg(anc[0])

    h_test.append(U_controlled_gate, definition)
    h_test.h(anc[0])
    
    if measure :
        h_test.measure(0, 0)
    
    # visualize it
    #print (h_test.decompose())
    
    if sim :
        # measure the ancilla
        avg_Z = sigma_z(h_test)
        return avg_Z
    else :
        return h_test
#-------------------

def inner_1D (X, W, i, j, sim=True):
    x, w = X[i], W[j]
    return inner_1D_v (x, w, sim=sim)
    
def inner_1D_v (x, w, sim=True):    
    nx = np.linalg.norm(x)
    ax = x/nx
    nw = np.linalg.norm(w)
    aw = w/nw
    z  = prep_inner_1D (x/nx, w/nw, sim=sim)
    return z * nx * nw if sim else { 'qc': z, 'normalization-factor': nx * nw}
    
def split_vector (vec, k = 16):
    return  np.split(vec, k)

def split_to_partials (x, w, k):
    x_chunks = np.split(x, k)
    w_chunks = np.split(w, k)
    partials = []
    for x, w in zip(x_chunks, w_chunks) :
        z = inner_1D_v (x, w, sim=False)
        partials.append(z)
    return partials
    
def verify_partials (X, W, i, j, k):
    x_chunks = np.split(X[i], k)
    w_chunks = np.split(W[j], k)
    #print (len(x_chunks))
    ip = 0
    for c ,(x, w) in enumerate(zip(x_chunks, w_chunks)) :
        z = inner_1D_v (x, w, sim=True)
        #print (z['qc']); exit (0) #qc0)
        print (f'{c} Partial z:{z:.3f} dot:{np.dot(x,w):.3f}')
        ip += z
        
    Z8 = inner_1D(X, W, i, j)
    print (f'Partial [{i},{j}] DP sum: {ip:.4f} QC-8: {Z8:.4f} NP-DOT: {np.dot(X[i], W[j]):.4f}')

def flatten (total):
    circs = [] # 512x16 = 8192
    norms = [] # 8192
    for partial in total:
        for item in partial :
            circs.append(item['qc'])
            norms.append(item['normalization-factor'])
    return circs, norms

def save_partials (total, k, folder='.', base_filename='partials'):
    circuits, factors = flatten (total)
    
    # 1. Save the Quantum Circuits using QPY (Binary)
    name = f'{folder}/{base_filename}-{k}'
    with open(f"{name}.qpy", "wb") as f:
        qpy.dump(circuits, f)

    # 2. Save the Normalization Factors (JSON)
    with open(f"{name}_factors.json", "w") as f:
        json.dump(factors, f)

    print(f"Saved {len(circuits)}/{len(factors)} partial circs/norms to {name}.")
    
def load_partials (folder='.', base_filename='partials', k=16):
    """
    Loads and reconstructs the buffer list.
    """
    t0 = time.time()
    
    # 1. Load the Circuits
    name = f'{folder}/{base_filename}-{k}'
    print (f'[LOAD] Loading circuits from {folder}/{name}.qpy')
    
    with open(f"{folder}/{name}.qpy", "rb") as f:
        circuits = qpy.load(f)

    # 2. Load the Factors
    print (f'[LOAD] Loading norm factors from {folder}/{name}_factors.json')
    with open(f"{folder}/{name}_factors.json", "r") as f:
        factors = json.load(f)

    # 3. Reconstruct the dictionary list
    total = []
    c_chunks = [circuits[i:i + k] for i in range(0, len(circuits), k)]
    n_chunks = np.split(np.array(factors), len(factors)//k)
    
    for citem, nitem in zip(c_chunks, n_chunks) :
        partial = []
        for c, f in zip(citem, nitem) :
            partial.append({'qc': c, 'normalization-factor': f})
        total.append (partial)
        
    e0 = time.time() - t0    
    print (f'[LOAD] Loaded {len(circuits)} circuits, {len(factors)} factors for K:{k} in {e0:.2f}s.')
    return total
    
def stage1_map_save (folder='.', mode='random', k=16):
    # Load X, W datapoints - For Analytical Sim
    # [CAL] Shapes X:(8, 256) W: (256, 64) Loaded calibration data from calibration/mnist-trained/targeted_hw_probes.npz. 
    X, W = cal.load_calibration_probes(folder, fname=f'{mode}_hw_probes.npz')
    W = W.T
    
    # Split into 16 equal chunks (256 / 16 = 16)
    # Dim: 256 CNOT Count: 3970 Hardware Depth: 10392 (8q-data 1q-ancilla)
    # Dim: 16  CNOT Count: 187 Hardware Depth: 470
    #verify_partials (X, W, 0, 0, k)
    
    total = [] # 512
    
    # Shapes X:(8, 256) W: (256, 64)
    print (f'[MAP] Split Shapes X:{X.shape} W:{W.shape} K:{k}')
    
    t0 = time.time()
    for x in X:
        for w in W:
            # K = 16 (4 qubit circuits + norm factors)
            partials = split_to_partials (x, w, k)
            total.append(partials)
    
    e0 = time.time() - t0
    
    # K = 16 Mapped in 84.5s Total: 512  circs: 8192 norms:8192
    # K = 64 Mapped in 308.6s Total: 512 curcs/norms: 32768/32768
    print (f'[MAP] Mapped in {e0:.1f}s Total: {len(total)}') 

    # save them on disk
    save_partials (total, k)
    return

def analyze(num_probes=100, folder='.', shots=16384,  mode='random', jid=''): # qpu='least_busy',
    v_np, v_sim, calibration_buffer, _, _ = cal.calibration_prepare(num_probes, folder, shots,  mode) # qpu,
    
    # Get results from local zip
    path_zip      = f'calibration/mnist-trained/{mode}_job-{jid}.zip'
    json_filename = f'job-{jid}-result.json'
    
    print (f'[CAL] Get result from local zip {path_zip}/{json_filename}')
    v_hw          = cal.get_results_from_zip(path_zip, json_filename, calibration_buffer)
    
    #analyze_resilience(v_sim, v_hw) #, num_images=8, weights_per_image=64)
    cal.analyze_hardware_resilience(v_sim[:100], v_hw[:100])
    #plot_binned_kingston_constant(f'{prefix}{num_probes}', v_np, v_hw, v_fit)

 
# len = 16 
def dot_partial (partial):
    dp = 0
    for item in partial:
        qc = item['qc']
        nf = item['normalization-factor']
        probs = simulate_svs ([qc])[0]
        dp += (probs[0] - probs[1]) * nf
    return dp


def stage2_hw_execute (folder, mode, k, shots, qpu_name, saveFileName=None):
    X, W = cal.load_calibration_probes(folder, fname=f'{mode}_hw_probes.npz')
    
    # 512, 16 -> {'qc':...,'normalization-factor': f }
    total           = load_partials (folder='.', k=k) # 512
    circs, norms    = flatten(total)
    
    print (f'[RUN] Executing {len(circs)} circuits. K:{k} Shots: {shots} QPU: {qpu_name}')
    
    # Exec in batch mode
    job_ids, backend_name = hw.sample_circuits_batch_async(circs, qpu_name, shots=shots)

    # Save Job ids
    if saveFileName:
        print (f'[RUN] Saving {len(job_ids)} Jobs to {saveFileName}')
        with open(saveFileName, 'w') as file:
            json.dump(job_ids, file, indent=4)
    
    return job_ids, backend_name
    
def test_verify_partials (folder, mode, k):
    # X: 8,256 W: 256,64
    X, W = cal.load_calibration_probes(folder, fname=f'{mode}_hw_probes.npz')
    W = W.T
    #verify_partials (X, W, 7, 63, k); exit (0)
    
    # 512, 16 -> {'qc':...,'normalization-factor': f }
    total = load_partials (folder='.', k=k) # 512
    
    #i, j = 3, 12 # i[0,7], j[0,63]
    for i in range (3):
        for j in range (10) :
            dotF = inner_1D(X, W, i, j)
            dotP = dot_partial(total[(i*64) + j])
            dotC = np.dot(X[i], W[j])
            
            print (f'X[{i}] W[{j}]: FullQ: {dotF:.6f} Partial:{dotP:.6f} Classic: {dotC:.6f}')
    
    #circs, _ = flatten(total)
    #print (f'Execute {len(circs)} circuits')

# Retrieve results from Batch execution using a job ids JSON file, optionally save
def retrieve_circuits_async_results(job_ids, save_filename=None): #, qpu_name):
    from qiskit_ibm_runtime import QiskitRuntimeService
    import time

    service = QiskitRuntimeService()
    combined_results = []
    
    print(f"Tracking {len(job_ids)} jobs from HW.") # on {qpu_name}...")
    
    # 1. Retrieve job objects from the IBM Quantum service
    jobs = [service.job(jid) for jid in job_ids]
    
    # 2. Wait until all jobs have finished processing
    completed_jobs = 0
    while completed_jobs < len(jobs):
        completed_jobs = 0
        for job in jobs:
            status = job.status()
            if status in ["DONE", "CANCELLED", "ERROR"]:
                completed_jobs += 1
                if status == "ERROR":
                    raise RuntimeError(f"Job {job.job_id()} failed with error: {job.error_message()}")
        
        if completed_jobs < len(jobs):
            print(f"Waiting... ({completed_jobs}/{len(jobs)} jobs finished)")
            time.sleep(10)  # Check status every 10 seconds
            
    print("\nAll jobs finished successfully! Merging results...")
    
    # 3. Reconstruct and merge results in the correct order
    for job in jobs:
        job_result = job.result()
        # V2 Primitives wrap execution results inside PrimitiveResult / PubResult objects
        for pub_result in job_result:
            combined_results.append(pub_result)
            
    print(f"Merged total of {len(combined_results)} circuit results.")
    
    # 4. Optional: Save the combined results to a local file using pickle
    if save_filename:
        # Append .pkl if the user didn't specify it
        if not save_filename.endswith('.pkl'):
            save_filename += '.pkl'
                
        with open(save_filename, 'wb') as f:
            pickle.dump(combined_results, f)
            
        print(f"Successfully saved combined results locally to '{save_filename}'.")
            
    return combined_results

# -- Load job ids from file and extract results, and save combined results
def retrieve_results_from_jobids_file(prefix="ex2_sorted_mapreduce"): #, qpu_name="ibm_kyoto"):
    """
    Loads an array of job IDs (even if single-quoted) and retrieves/merges results.
    """
    filename = f'{prefix}_jobids.json'
    try:
        with open(f'{filename}', 'r') as file:
            content = file.read().strip()
            
        # Parse safely whether it uses single or double quotes
        job_ids = ast.literal_eval(content)
        
        # Proactively fix and overwrite the file to standard double-quoted JSON
        #with open(filename, 'w') as file:
        #    json.dump(job_ids, file, indent=4)
            
    except FileNotFoundError:
        print(f"Error: The file '{filename}' was not found.")
        return None
    except (ValueError, SyntaxError):
        print(f"Error: The file '{filename}' has invalid syntax.")
        return None

    if not isinstance(job_ids, list) or len(job_ids) == 0:
        print(f"Error: Expected a non-empty list of IDs, but got: {type(job_ids)}")
        return None

    print(f"Successfully loaded and formatted {len(job_ids)} job IDs from {filename}.")
    
    # Invoke your existing retrieval function
    results = retrieve_circuits_async_results(job_ids, f'{prefix}_results') #, qpu_name)
    
    return results

# Load combined batch results from .pkl - Calc counts/probs
def load_saved_results(filename="ex2_sorted_mapreduce_results.pkl"):
    """
    Instantly loads your merged Qiskit results from your local drive.
    """
    with open(filename, 'rb') as f:
        combined_results = pickle.load(f)
    
    print(f"Loaded {len(combined_results)} circuit results from local cache.")

    # Calc counts/probs
    return process_mapreduce_results(combined_results)

def process_mapreduce_results(combined_results):
    """
    Parses Qiskit V2 Primitive results to extract bitstring occurrences 
    and relative frequencies for MapReduce sorting.
    """
    parsed_data = []

    print(f"Processing {len(combined_results)} circuit results...")

    for index, pub_result in enumerate(combined_results):
        # 1. Get the data container (V2 Primitives group data by classical register name)
        # We dynamic-fetch the first available register key (usually 'meas' or 'c')
        reg_names = list(pub_result.data.keys())
        if not reg_names:
            print(f"Warning: No measurement data found in circuit index {index}.")
            continue
            
        primary_reg = reg_names[0]
        data_layer = getattr(pub_result.data, primary_reg)
        
        # 2. Extract raw counts (occurrences of each bitstring)
        counts = data_layer.get_counts()
        
        # 3. Extract or compute quasi-probabilities (relative frequencies)
        # If your runtime environment provides pre-computed fractions:
        if hasattr(data_layer, 'get_quasi_probs'):
            quasi_probs = data_layer.get_quasi_probs()
        else:
            # Fallback: Manually compute frequencies from counts
            total_shots = sum(counts.values())
            quasi_probs = {bitstr: count / total_shots for bitstr, count in counts.items()}

        # 4. Store a structured dictionary for your MapReduce phase
        parsed_data.append({
            "circuit_index": index,
            "counts": counts,
            "quasi_probs": quasi_probs
        })

    print("Data parsing complete.")
    return parsed_data

def dot_partial_hw(partial):
    """
    Computes a full 256-dim inner product by accumulating its 16 hardware execution 
    chunks and decoding the Hadamard test ancilla expectation value <Z> = P(0) - P(1).
    """
    dp = 0.0
    for item in partial:
        # Extract the runtime QPU probabilities mapped into this chunk
        probs = item['quasi_probs']
        
        # Calculate <Z> expectation value for the ancilla qubit.
        # Handles both integer keys (0, 1) and string keys ('0', '1') depending on your parser
        p0 = probs.get(0, probs.get('0', 0.0))
        p1 = probs.get(1, probs.get('1', 0.0))
        
        expectation_value = p0 - p1
        nf = item['normalization-factor']
        
        dp += expectation_value * nf
    return dp

def stage3_hw_reduce_batch(num_probes=100, folder='.', shots=16384, mode='random', pkl_filename="mapreduce_final_results.pkl", k=16):
    """
    Replaces your previous zip-file 'analyze' routine. Loads the flat pickle array, 
    reconstructs the 512 structured experiments, and evaluates hardware resilience.
    """
    # 1. Load the ideal simulation data using your existing cal helper
    v_np, v_sim, calibration_buffer, _, _ = cal.calibration_prepare(num_probes, folder, shots, mode)
    
    # 2. Load the raw parsed QPU counts/probabilities from your local pickle file
    print(f"[QPU] Loading batch results from local cache: {pkl_filename}")
    raw_qpu_outputs = load_saved_results(pkl_filename)
    
    # 3. Load your structured layout (contains the original circuits and norm factors)
    total_partials_layout = load_partials(folder=folder, base_filename='partials', k=k)
    
    # 4. Inject the QPU outputs sequentially back into the dictionary structure
    # Because both files are generated linearly, flat indices match perfectly.
    flat_idx = 0
    for partial_set in total_partials_layout:
        for item in partial_set:
            if flat_idx >= len(raw_qpu_outputs):
                raise ValueError("Mismatch: Layout expects more circuits than found in QPU results file!")
            
            # Map the precise dictionary containing quasi-probabilities
            item['quasi_probs'] = raw_qpu_outputs[flat_idx]['quasi_probs']
            flat_idx += 1
            
    print(f"[QPU] Successfully mapped {flat_idx} circuit executions to structural layout.")
    
    # 5. Reduce: Re-aggregate the 16 sub-chunks for all 512 experiments
    v_hw_all = np.array([dot_partial_hw(p_set) for p_set in total_partials_layout])
    
    # 6. Slice to match your probe requirement (e.g. 100 validation probes)
    v_sim_slice = v_sim[:num_probes]
    v_hw_slice = v_hw_all[:num_probes]
    
    # 7. Run your decision boundary proof and plot generation
    cal.analyze_hardware_resilience(v_sim_slice, v_hw_slice, save=True, fname=f'hardware_resilience_proof_{mode}.png')
    
    return v_sim_slice, v_hw_slice


# Usage:
# final_results = load_saved_results("mapreduce_final_results.pkl")

# --- Example Usage ---
# final_results = load_and_retrieve_from_file("ex2_sorted_mapreduce_jobids.json", "ibm_kyoto")

# Main
if __name__ == "__main__":
    folder      = 'calibration/mnist-trained'
    #folder      = 'calibration/mnist-untrained'
    #num_probes  = 100 # Random
    num_probes  = 512 # targeted
    shots       = 16384
    qpu         = 'ibm_kingston' #'least_busy'
    mode        = 'targeted' # 'random' 'mapreduce'
    qubits      = 4 # 2 #4
    features    = 256
    k           = features//(2 ** qubits)
    
    print (f'Sorted Probe MapReduce Qubits: {qubits} features: {features} Probes: {num_probes} K: {k} Shots: {shots}')
    
    # --- Tests
    #test_verify_partials (folder, mode, k)
    #exit (0)
    # 3. PREP Save partial probes - takes 90s, run once only to save 4-qubit partials, 5m 2-qubit
    #stage1_map_save(folder, mode, k) # num_probes,
    #exit (0)
    # -------
    
    # 1. -------- Execution in HW
    # Sorted Probe MapReduce Qubits: 4 features: 256 Probes: 512 K: 16 Shots: 16384
    #Executing 8192 circuits. K:16 Shots: 16384 QPU: ibm_kingston
    # Note: NON-BATCH FAILS at the end - Job submitted successfully! ID: d93t274ql68s73c8qcn0 
    # New: THIS WILL Submit in batches
    #job_ids, backend_name = stage2_hw_execute (folder, mode, k, shots, qpu, saveFileName='ex2_sorted_mapreduce_jobids.json')
    #exit (0)
    
    # 2. Reduce/Analyse HW BATCHED results - 
    # ex2_sorted_mapreduce_jobids.json contains collected Job IDs form HW
    # Fetch combined results from batch JobIDs json and save them.
    final_results = retrieve_results_from_jobids_file(prefix="ex2_sorted_mapreduce")
    exit (0)
    
    # Batch Reduce
    #final_results = load_saved_results(filename="ex2_sorted_mapreduce_results.pkl")
    #mapreduce_inputs = process_mapreduce_results (final_results)
    v_sim, v_hw = stage3_hw_reduce_batch(
        num_probes=num_probes, 
        folder='.', 
        mode=mode, 
        pkl_filename="ex2_sorted_mapreduce_results.pkl", 
        k=k
    )
    
    exit (0)
    #-----------
    
