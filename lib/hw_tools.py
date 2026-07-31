from qiskit_ibm_runtime import (
    QiskitRuntimeService,
    Session,
    SamplerV2 as Sampler,
    EstimatorV2 as Estimator,
)
from qiskit.compiler import transpile

# Get a specific backend or least busy: qpu_name = 'least_busy'
def get_backend(qpu_name='least_busy') :
    # initialize service to access real backends
    service = QiskitRuntimeService()

    # Run on HW - https://docs.quantum.ibm.com/guides/get-qpu-information
    # 'least_busy' Don't work with dynamic_circuits=True
    if qpu_name == 'least_busy': 
        backend_h   = service.least_busy(operational=True, simulator=False)
    else:
        backend_h   = service.backend(qpu_name)
        
    return backend_h

# Find backends that support dynamic circuits
def get_dynamic_backends():
    service     = QiskitRuntimeService()
    dc_backends = service.backends(dynamic_circuits=True)
    return dc_backends
    
# Transpile an array of circuits for a given backend
def transpile_circuits(circs, backend):
    return [transpile(qc, backend) for qc in circs]
 
# Sample an array of circuits in HW 
def sample_circuits(circs, qpu_name, shots=1024):
    from qiskit_ibm_runtime import SamplerV2 as Sampler
    backend = get_backend(qpu_name) 
    print (f'Sample in HW using backend {backend.name} Shots: {shots}')
    
    # Qiskit 2.0/1.4 - Need to transpile circuits
    transp  = transpile_circuits (circs, backend)
    session = Session(backend=backend)
    sampler = Sampler(mode=session) #StatevectorSampler()
    job     = sampler.run(transp, shots=shots) 
    result  = job.result()
    session.close() # Release resources else The session stays as 'Pending'
    return result

# Sample an array of circuits in HW asynchronously
def sample_circuits_async(circs, qpu_name, shots=1024):
    from qiskit_ibm_runtime import SamplerV2 as Sampler
    backend = get_backend(qpu_name) 
    print(f'Submitting to HW using backend {backend.name} (Shots: {shots})...')
    
    # Qiskit 2.0/1.4 - Transpile circuits
    transp = transpile_circuits(circs, backend)
    
    # Initialize SamplerV2 directly in job mode using the backend 
    # instead of an interactive block session
    sampler = Sampler(mode=backend)
    
    # Submit asynchronously. This returns instantly.
    job = sampler.run(transp, shots=shots) 
    
    print(f'Job submitted successfully! ID: {job.job_id()}')
    
    # Return immediately with the identifiers
    return job.job_id(), backend.name

"""
# Sample an array of circuits in HW asynchronously
# FAILS: Running 8,192 circuits with a high shot count of 16,384 shots creates a major bottleneck
def sample_circuits_batch_async(circs, qpu_name, shots=1024):
    from qiskit_ibm_runtime import SamplerV2 as Sampler, Batch
    backend = get_backend(qpu_name) 
    print(f'[EXEC] Submitting to HW using backend {backend.name} (Shots: {shots})...')
    
    # Qiskit 2.0/1.4 - Transpile circuits
    transp = transpile_circuits(circs, backend)
    
    # 1. Define IBM hardware single-job circuit limit
    MAX_SHOTS_PER_JOB = 10_000_000 # THIS IS TOO BIG WILL FAIL!
    circuits_per_job = MAX_SHOTS_PER_JOB // shots
    
    # 2. Chunk your circuits into legal size limits
    circuit_chunks = [transp[i:i + circuits_per_job] for i in range(0, len(transp), circuits_per_job)]
    
    job_ids = []
    
    # 3. Use Batch context to parallelize classical overhead and maintain queue priority
    with Batch(backend=backend) as batch:
        sampler = Sampler(mode=batch)
        
        for chunk in circuit_chunks:
            # Submit each chunk asynchronously
            job = sampler.run(chunk, shots=shots)
            job_ids.append(job.job_id())
    
    print(f'[EXEC] MAX_SHOTS_PER_JOB={MAX_SHOTS_PER_JOB} circuits_per_job={circuits_per_job}')
    print(f'[EXEC] Successfully submitted {len(job_ids)} jobs into a Batch! Job IDs: {job_ids}')
    
    # Return all job IDs so you can track/retrieve them asynchronously later
    return job_ids, backend.name
"""

def sample_circuits_batch_async(circs, qpu_name, shots=16384):
    from qiskit_ibm_runtime import SamplerV2 as Sampler, Batch
    backend = get_backend(qpu_name) 
    print(f'[EXEC] Submitting {len(circs)} circuits to {backend.name} (Shots: {shots})...')
    
    # Transpile the circuits
    transp = transpile_circuits(circs, backend)
    
    # CRITICAL FIX 1: Override your math completely. 
    # Force smaller, digestible payloads of 150 circuits per job.
    # Total Jobs = 8192 / 150 = ~55 parallel jobs.
    circuits_per_job = 150 
    
    # Chunk the payload into smaller sizes
    circuit_chunks = [transp[i:i + circuits_per_job] for i in range(0, len(transp), circuits_per_job)]
    
    job_ids = []
    
    # CRITICAL FIX 2: Inject explicit max_time to handle long pending queue delays
    # This prevents the platform from closing the context early.
    with Batch(backend=backend, max_time="8h") as batch:
        sampler = Sampler(mode=batch)
        
        for chunk in circuit_chunks:
            # Submit chunk asynchronously 
            job = sampler.run(chunk, shots=shots)
            job_ids.append(job.job_id())
    
    print(f'[EXEC] Generated {len(circuit_chunks)} parallel job payloads. circuits_per_job={circuits_per_job}')
    print(f'[EXEC] Successfully batched Job IDs: {job_ids}')
    
    return job_ids, backend.name

# 'd7t1fqaudops7397e420'    
def retrieve_job_results (jid):
    # initialize service to access real backends
    service     = QiskitRuntimeService(
        channel='ibm_cloud', # Ensure you use 'ibm_cloud' for CRN-based accounts
        instance='crn:v1:bluemix:public:quantum-computing:us-east:a/2e1dcded50ac418688a8a2b91f2cf4b0:a14e1772-c766-4afe-b10e-dcf1ab387b3d::'
    )
    job         = service.job(jid)
    job_result  = job.result() # This will block if Pending
    return job_result

def check_recent_jobs(limit=5):
    service = QiskitRuntimeService()
    # This will list jobs that haven't expired yet
    recent_jobs = service.jobs(limit=limit)
    for j in recent_jobs:
        print(f"ID: {j.job_id()} | Status: {j.status()} | Created: {j.creation_date}")
    
"""
=========================================================
Get the Cumulative noise_level For a Circuit HW Depth 
    and 1Q, 2Q error rates.
=========================================================
noise_level ($\\lambda_{\\text{cumulative}}$) is not a static constant; it is an exponential function of your circuit's total depth, layout, and physical hardware error rates.
Mathematically, your quantum information must "survive" every single gate operation. If it encounters a series of single-qubit gates ($N_{\text{1Q}}$) and two-qubit entangling gates ($N_{\text{2Q}}$), its overall survival probability is the product of surviving each individual step:
    $$\\text{Survival Probability} = (1 - noise_level) = (1 - e_{1Q})^{N_{1Q}} * (1 - e_{2Q})^{N_{2Q}}$$ 

Rearranging this gives you the exact formula for your simulator's parameter:
    $$\text{noise_level} = 1 -  (1 - e_{\text{1Q}})^{N_{\text{1Q}}} * (1 - e_{\text{2Q}})^{N_{\text{2Q}}} $$ 
Sample:
    backend_name, median_1q, median_2q, median_eps = fetch_live_ibm_error_rates(backend_name='ibm_kingston')

    # cumulative noise: (0.9999999...)
    hw_depth = 9000 
    noise_level = calculate_cumulative_noise (hw_depth, median_1q, median_2q)
"""
def calculate_cumulative_noise(depth_hw, error_1q=0.0002, error_2q=0.0019):
    """
    Calculates the cumulative noise_level (lambda) for a given circuit depth.
    
    Parameters:
    -----------
    depth : int
        The HARDWARE depth of the compiled quantum circuit.
    error_1q : float
        The single-qubit gate error rate (default: ibm_kingston median ~0.02%).
    error_2q : float
        The two-qubit gate error rate (default: ibm_kingston median ~0.19%).
    architecture_preset : str
        Overrides error rates if using a known hardware layout profile.
        
    Returns:
    --------
    float
        The cumulative noise_level (lambda) bounded between [0.0, 1.0].
    """
    
    # Standard QML assumption: A single layer of execution depth usually contains 
    # roughly 1 entangling layer (2Q) and 1 local rotational layer (1Q).
    n_1q_gates = depth_hw
    n_2q_gates = depth_hw
    
    # Calculate the continuous probability of a state surviving all gates intact
    survival_probability = ((1.0 - error_1q) ** n_1q_gates) * ((1.0 - error_2q) ** n_2q_gates)
    
    # The cumulative noise_level (lambda) is the probability of total depolarization
    cumulative_noise = 1.0 - survival_probability
    
    return np.clip(cumulative_noise, 0.0, 1.0)


def fetch_live_ibm_error_rates(backend_name="ibm_kingston"):
    """
    Connects to IBM Quantum live cloud services to safely parse error rates
    using BackendV2 target instructions, filtering out non-gate properties.
    """
    try:
        # 1. Establish secure cloud tunnel credentials
        service = QiskitRuntimeService() 
        
        backend = service.backend(backend_name)
        target = backend.target  # Modern BackendV2 interface dictionary
        
        errors_1q = []
        errors_2q = []
        errors_readout = []
        
        # 2. Iterate through legitimate compiled instruction properties
        for inst_name in target.operation_names:
            # Skip resets or measurement definitions that lack a gate profile
            if inst_name in ['reset', 'measure', 'delay', 'barrier']:
                continue
                
            inst_map = target[inst_name]
            if inst_map is None:
                continue
                
            for qubits, properties in inst_map.items():
                if properties is not None and hasattr(properties, 'error'):
                    if properties.error is not None:
                        err_val = float(properties.error)
                        
                        # Sort into registers by actual physical qubit footprint
                        if len(qubits) == 1:
                            errors_1q.append(err_val)
                        elif len(qubits) == 2:
                            errors_2q.append(err_val)
        
        # 3. Safely capture dedicated read error metrics across all physical pins
        for q in range(backend.num_qubits):
            meas_props = target['measure'].get((q,))
            if meas_props is not None and hasattr(meas_props, 'error') and meas_props.error is not None:
                errors_readout.append(float(meas_props.error))

        # 4. Fallback guard if an isolated dev cluster returns an empty array
        median_1q = float(np.median(errors_1q)) if errors_1q else 0.0002
        median_2q = float(np.median(errors_2q)) if errors_2q else 0.0019
        median_eps = float(np.median(errors_readout)) if errors_readout else 0.0076
        
        #print(f"📡 Successfully synced clean live telemetry parameters for {backend_name}!")
        return backend_name, median_1q, median_2q, median_eps
        
    except Exception as e:
        #print(f"⚠️ Live fetch safely caught exception: ({e}). Deploying calibrated paper baselines.")
        return 0.0002, 0.0019, 0.0076
    