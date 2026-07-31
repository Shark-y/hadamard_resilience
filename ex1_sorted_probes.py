import sys
sys.path.append('lib')

import htest_calibrator as cal
import numpy as np
import htest_sampler as sampler

"""
Sorted Probe experiment
    Goal: Shows the HT resilience effect is real.
"""
# In HW
def execute(num_probes=100, folder='.', shots=16384, qpu='least_busy', mode='random'): 
    # prepare
    v_np, v_sim, calibration_buffer, _, _ = cal.calibration_prepare(num_probes, folder, shots,  mode) # qpu,
    circs = cal.get_circuits (calibration_buffer)
    
    # Uncoment to Execute in HW...
    print (f'[CAL] Running in hardware QPU: {qpu} Shots:{shots} Probes:{num_probes} Circuits: {len(circs)}')
    #jid, name = hw.sample_circuits_async(circs, qpu, shots)

"""
HW analysis based on a Job ID - This is what the 8-qubit probes return
--- Physical Hardware Analysis (100 Probes) ---
Sign Preservation (Decision Stability): 52.00%
Rank Preservation (Spearman Rho):      0.0818
Numerical Precision (Pearson R):       0.0645
-----------------------------------------------   
"""
def analyze(num_probes=100, folder='.', shots=16384, qpu='least_busy', mode='random', jid=''): 
    v_np, v_sim, calibration_buffer, _, _ = cal.calibration_prepare(num_probes, folder, shots,  mode) # qpu,
    
    # Get results from local zip
    path_zip      = f'calibration/mnist-trained/{mode}_job-{jid}.zip'
    json_filename = f'job-{jid}-result.json'
    
    print (f'[CAL] Get result from local zip {path_zip}/{json_filename}')
    v_hw          = cal.get_results_from_zip(path_zip, json_filename, calibration_buffer)
    
    #analyze_resilience(v_sim, v_hw) #, num_images=8, weights_per_image=64)
    cal.analyze_hardware_resilience(v_sim[:100], v_hw[:100])
    #plot_binned_kingston_constant(f'{prefix}{num_probes}', v_np, v_hw, v_fit)

"""
This is what the HW should return to prove the Effect
--- Physical Hardware Analysis (100 Probes) ---
Sign Preservation (Decision Stability): 97.27%
Rank Preservation (Spearman Rho):      0.9875
Numerical Precision (Pearson R):       0.9884
-----------------------------------------------
"""
def analyze_baseline(num_probes=100, folder='.', shots=16384, mode='random', noise_level=0.5290, readout_error=0.2350): 
    v_np, v_sim, calibration_buffer, X, W = cal.calibration_prepare(num_probes, folder, shots, mode) 
    
    sampler.set_global_options(shots=shots, noise_level=noise_level, readout_error=readout_error)

    print (f'{sampler.version()}')
    v_twin = sampler.dot_2D_vectorized(X, W).flatten()

    #cal.analyze_resilience(v_sim, v_twin) #, num_images=8, weights_per_image=64)
    cal.analyze_hardware_resilience(v_sim, v_twin) #[:100]

# Main
if __name__ == "__main__":
    folder      = 'calibration/mnist-trained'
    #folder      = 'calibration/mnist-untrained'
    #num_probes  = 100 # Random
    num_probes  = 512 # targeted
    shots       = 16384
    qpu         = 'ibm_kingston' #'least_busy'
    mode        = 'targeted' # 'random'
    
    # Collected JOBs
    #jid = 'd7t1fqaudops7397e420' # 3 probe (test)
    #jid = 'd7t3di2udops7397gb7g' # 100 RANDOM probe untrained
    #jid = 'd7t8fsaudops7397lrbg' # 100 RANDOM probe trained
    jid = 'd7tudovljm6s73bd54q0' # 512 SORTED probe experiment
    
    # Run calibration in HW
    #execute(num_probes, folder, shots=shots, qpu=qpu, mode=mode)  
    #exit (0)
    
    # Analyze HW results 512 sorted - jid = 'd7tudovljm6s73bd54q0'
    analyze(num_probes, folder, shots=shots, mode=mode, jid=jid)  #qpu=qpu,

    # What we desire for the 4-qubit partial probes
    #analyze_baseline(num_probes, folder, shots=shots, mode=mode)