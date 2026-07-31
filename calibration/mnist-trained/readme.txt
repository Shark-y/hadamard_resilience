Quantum Py Simulator type: sv-evolve Shots: 16384 Device: CPU Stackmode: buffer
Shape Train X:(60000, 256) Y:(60000, 10) Test X:(10000, 256) Y:(10000,)
NN I=256 O=10 H=128 epochs=10 batch size: 8 LR:0.01
NN Train Batch Shape (8, 256) len: 7500
NN Test Batch Shape (8, 256) len: 1250
Quantum Analytical Sampler Shots:16384 Gate noise:0.0 Readout error:0.0
Trained Batch: 0/7500 for 10 epochs. Time:0.003s
Train time: 16.734s Total Circuits: 82800000
Eval on Test. Accuracy: 0.952 time:0.342s
Saving calibration data to hdot/calibration/mnist-trained
[CAL] Saved 1 Calibration probes. X:(1, 256), W:(128, 256) to hdot/calibration/mnist-trained/hw_probes.npz
[CAL] ERROR: Dimension mismatch! X features (256) != W rows (128)
[CAL] Preping circuits for shapes X:(1, 256) W:(256, 128)
[CAL] Prep Buffer size: 128 elapsed: 19.21s
Successfully 'baked' 100 probes to hdot/calibration/mnist-trained/htest_probes

Loaded 100 persistent probes from base calibration/mnist-trained/htest_probes.
[CAL] Loaded Persistent probes buffer of size 100 Circuits:100 Folder: calibration/mnist-trained
[CAL] Loaded calibration data from calibration/mnist-trained/hw_probes.npz. Shapes X:(1, 256) W: (128, 256)
[CAL] ERROR: Dimension mismatch! X features (256) != W rows (128)
[CAL] Loaded probes of Shape X:(1, 256), W:(256, 128)
[CAL] Quantum Analytical Sampler Shots:16384 Gate noise:0.0 Readout error:0.0
[CAL] Running in hardware QPU: least_busy Shots:16384 Probes:100
Sample in HW using backend ibm_fez Shots: 16384

[CAL] Loaded calibration data from calibration/mnist-trained/hw_probes.npz. Shapes X:(1, 256) W: (128, 256)
[CAL] ERROR: Dimension mismatch! X features (256) != W rows (128)
[CAL] Loaded probes of Shape X:(1, 256), W:(256, 128)
[CAL] Quantum Analytical Sampler Shots:16384 Gate noise:0.0 Readout error:0.0
[CAL] Get result from local zip calibration/mnist-trained/job-d7t8fsaudops7397lrbg.zip/job-d7t8fsaudops7397lrbg-result.json
Calibration Complete! Use these in your Sim:
Noise Level: 0.5248 | Readout Error: 0.2327
Quantum Analytical Sampler Shots:16384 Gate noise:0.5248368306897737 Readout error:0.2327207172629977
Calibration Fidelity (R^2): 0.1754
Binned Calibration Fidelity (R^2): 0.4257

Quantum Py Simulator type: sv-evolve Shots: 16384 Device: CPU Stackmode: buffer
Shape Train X:(60000, 256) Y:(60000, 10) Test X:(10000, 256) Y:(10000,)
NN I=256 O=10 H=128 epochs=10 batch size: 8 LR:0.01
NN Train Batch Shape (8, 256) len: 7500
NN Test Batch Shape (8, 256) len: 1250
Quantum Analytical Sampler Shots:16384 Gate noise:0.5248 Readout error:0.2327
Trained Batch: 0/7500 for 10 epochs. Time:0.003s
Train time: 16.156s Total Circuits: 82800000
Eval on Test. Accuracy: 0.939 time:0.192s

============= Sorted Probe Experiment
Quantum Py Simulator type: sv-evolve Shots: 16384 Device: CPU Stackmode: buffer
Shape Train X:(60000, 256) Y:(60000, 10) Test X:(10000, 256) Y:(10000,)
NN I=256 O=10 H=128 epochs=10 batch size: 8 LR:0.01
NN Train Batch Shape (8, 256) len: 7500
NN Test Batch Shape (8, 256) len: 1250
Quantum Analytical Sampler Shots:16384 Gate noise:0.0 Readout error:0.0
Trained Batch: 0/7500 for 10 epochs. Time:0.000s
Train time: 15.558s Total Circuits: 82800000
Eval on Test. Accuracy: 0.954 time:0.157s
Calibration Shapes: X: (60000, 256), W: (256, 128)
Saving targeted calibration data to hdot/calibration/mnist-trained
[CAL] Created TARGETED Subspace: X: (8, 256) W:(256, 64) to hdot/calibration/mnist-trained/targeted_hw_probes.npz
[CAL] Preping circuits for shapes X:(8, 256) W:(256, 64)
[CAL] Prep Buffer size: 512 elapsed: 95.21s

-- Execution
Loaded 512 persistent probes from base calibration/mnist-trained/targeted_htest_probes.
[CAL] Loaded Persistent probes buffer of size 512 Circuits:512 Folder: calibration/mnist-trained
[CAL] Loaded calibration data from calibration/mnist-trained/targeted_hw_probes.npz. Shapes X:(8, 256) W: (256, 64)
[CAL] Loaded probes of Shape X:(8, 256), W:(256, 64)
[CAL] Quantum Analytical Sampler Shots:16384 Gate noise:0.0 Readout error:0.0
[CAL] Running in hardware QPU: ibm_kingston Shots:16384 Probes:512 Circuits: 512
Sample in HW using backend ibm_kingston Shots: 16384
