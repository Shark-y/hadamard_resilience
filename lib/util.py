import numpy as np

def resize_power2 (arr):
    """ Resize a 1-D array to the next higher power of 2 (pad with zero) """
    # Get the length of the original array
    original_length = len(arr)

    # Calculate the next power of 2
    power_of_2 = 1
    while power_of_2 < original_length:
        power_of_2 *= 2

    # Calculate the number of zeros to pad
    padding_amount = power_of_2 - original_length

    # Pad the array with zeros
    return np.pad(arr, (0, padding_amount), 'constant', constant_values=0)
    
def is_power_of_two(n):
    """Checks if a number is a power of two."""
    return n > 0 and (n & (n - 1) == 0)

def validate (arr):
    """ Validate arr is a power of 2 & resize (pad w/ zero) if not """
    # Note: min size must be 2. If len = 1 (is a power of 2)
    if len(arr) == 1:
        return np.pad(arr, (0, 1), 'constant', constant_values=0)
        
    return arr if is_power_of_two(len(arr)) else resize_power2 (arr)

# Add a classic register and measure the 1st qubit ancilla    
def add_measurement(qc, qubit=0):
    qc.add_register(ClassicalRegister(1))
    qc.measure (qubit,0)
    return qc

def get_depths(qc, basis_gates=['cx', 'id', 'rz', 'sx', 'x']) :
    """
    Get depths of a QC: General, Asymptothic, HW,  CX count
    """
    from qiskit import transpile
    transpiled_qc = transpile(qc, basis_gates=basis_gates)
    ops = transpiled_qc.count_ops()
    d0 = qc.depth()
    d1 = qc.decompose().depth()
    d2 = transpiled_qc.depth()
    cxc = ops.get('cx', 0)
    return d0, d1, d2, cxc