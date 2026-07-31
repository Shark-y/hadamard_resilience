import sys
sys.path.append('lib')

import htest_calibrator as cal
import numpy as np
import htest_sampler as sampler
import analysis

"""
100 random probe experiment used to calibrate the Analytical simulator.
    * Input: 100 Random inner products (X, W) from MNIST-16 data points (xi) and TRAINED weights (xi)
    * Output: Models the gate noise (lambda) and readout error (epsilon) from a HW QPU
    * Goal: lambda, epsilon can be used by the anlytical simulator to show the argmac noise resilience of a classifier
"""
# In HW
def execute(num_probes=100, folder='.', shots=16384, qpu='least_busy', mode='random'): 
    # prepare
    v_np, v_sim, calibration_buffer, _, _ = cal.calibration_prepare(num_probes, folder, shots, mode) # qpu,
    circs = cal.get_circuits (calibration_buffer)
    
    # Uncomment to Execute in HW...
    print (f'[CAL] Running in hardware QPU: {qpu} Shots:{shots} Probes:{num_probes} Circuits: {len(circs)}')
    #result = hw.sample_circuits(circs, qpu, shots)

def analyze(num_probes=100, folder='.', shots=16384, qpu='least_busy', mode='random'): 
    v_np, v_sim, calibration_buffer, X, W = cal.calibration_prepare(num_probes, folder, shots,  mode) # qpu,
    
    #jid = 'd7t1fqaudops7397e420' # 3 probe (test)
    #jid = 'd7t3di2udops7397gb7g' # 100 RANDOM probe untrained
    jid = 'd7t8fsaudops7397lrbg' # 100 RANDOM probe trained
    #jid = 'd7tudovljm6s73bd54q0' # 512 SORTED probe experiment
    
    """
    print (f'[CAL] Retrieve online job result for {jid}')
    result = hw.retrieve_job_results(jid)
    v_hw   = process_hw_results(result, calibration_buffer)
    """
    
    # Get HW results from local zip
    #path_zip      = 'calibration/mnist-untrained/100probe-job-d7t3di2udops7397gb7g.zip'
    path_zip      = f'calibration/mnist-trained/{mode}_job-{jid}.zip'
    json_filename = f'job-{jid}-result.json'
    
    print (f'[CAL] Get result from local zip {path_zip}/{json_filename}')
    v_hw          = cal.get_results_from_zip(path_zip, json_filename, calibration_buffer)
    
    # 100: Noise Level: 0.5290 | Readout Error: 0.2350
    true_noise, true_readout = cal.calibrate_noise_model_fixed_readout(v_sim, v_hw)
    
    print(f"Calibration Complete! Use these in your Sim:")
    print(f"Noise Level: {true_noise:.4f} | Readout Error: {true_readout:.4f}")
    
    sampler.set_global_options (noise_level=true_noise, readout_error=true_readout)
    print (sampler.version())
    v_fit  = sampler.dot_2D_vectorized(X, W).flatten()[:num_probes]
    
    ## One Final Metric 
    # If that number is $> 0.9$, your "Kingston Constant" is statistically undeniable.
    correlation = np.corrcoef(v_hw, v_fit)[0, 1]
    print(f"Calibration Fidelity (R^2): {correlation:.4f}")

    # Plot calibration curves
    prefix = 'trained-'
    analysis.plot_calibration_lines(f'{prefix}{num_probes}', v_np, v_sim, v_hw, v_fit)    
    analysis.plot_cleaned_calibration(f'{prefix}{num_probes}', v_np, v_hw, v_fit)
    analysis.plot_binned_kingston_constant(f'{prefix}{num_probes}', v_np, v_hw, v_fit)
    

# Main
if __name__ == "__main__":
    folder      = 'calibration/mnist-trained'
    #folder      = 'calibration/mnist-untrained'
    num_probes  = 100 # Random
    #num_probes  = 512 # targeted
    shots       = 16384
    qpu         = 'ibm_kingston' #'least_busy'
    #mode        = 'targeted' # 
    mode        = 'random'
    
    # Uncommeent to Run calibration in HW
    #execute(num_probes, folder, shots=shots, qpu=qpu, mode=mode)  
    #exit (0)
    
    # Run analysis
    analyze(num_probes, folder, shots=shots, qpu=qpu, mode=mode)  
