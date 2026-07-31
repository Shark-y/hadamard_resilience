# Quantifying the Hadamard Resilience Effect and the Coherence Gap in NISQ-Era Classifiers

We report on a fundamental disparity between stochastic noise models and algorithmic performance in NISQ-era classifiers. Utilizing the ibm\_kingston processor, we characterize the "Kingston Constant" (k ~ 0.07), representing a 93\% signal magnitude collapse.
Despite this decay, we demonstrate via a calibrated digital twin that a Hadamard Test based Perceptron maintains a 93.9\% accuracy for the MNIST dataset, validating our proposed Hadamard Resilience Effect under depolarizing noise floors. Through parametric simulation, we establish a critical gate noise phase transition at lambda ~ 0.65 where topological rank preservation breaks down. Furthermore, physical execution at high feature depths (N = 256) reveals a systemic divergence---the "Coherence Gap" (delta_rho ~ 0.91)---where physical hardware classification accuracy collapses to 53.0\% due to a "Coherence Wall" at a circuit depth (D ~ 10K) exceeding the hardware's resilient depth limit. 
This gap isolates coherent phase errors, rather than stochastic depolarizing noise, as the primary barrier to scaling quantum linear layers, establishing a predictive operational boundary for NISQ classification architectures.

## Folder Layout

* ex0_100_probe.py: 100 random probe experiment used to calibrate the Analytical simulator.
* ex1_sorted_probes.py: Sorted Probe experiment. Goal: To show the HT resilience effect is real.
* ex2_sorted_mapreduce.py: Hardware proof-of-concept on ibm\_kingston to fragment the N = 256 dimensional Hilbert space into k = 64, 2-qubit sub-vectors. This partitioning restricts the active circuit depth per circuit insulating the preparation phase from the coherent phase drifts.
* lib : Utility code.

## Intuition behind Rank-Invariance and Intrinsic Noise Resilience of ArgMax
We seek experimental proof that the Argmax function (the prediction step of a forward pass of a neural network), has intrinsic noise resilience.
The core of our thesis is illustrated in Fig. 1, under signal decay, noise pushes values uniformly toward baseline equilibrium (0.25).
Even so, the classifier will succeed as Argmax(P_ideal) = Argmax(P_noisy) = 01.

![](img/fig1.png "Rank-Invariance og Argmax")
