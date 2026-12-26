# Benchmark Datasets and Multi-Domain Evaluation

## Forensic Benchmark Datasets
- **FaceForensics++ (FF++)**: The standard academic benchmark comprising 1,000 pristine video sequences manipulated using five algorithmic methods: Deepfakes, Face2Face, FaceSwap, FaceShifter, and NeuralTextures, distributed across pristine, light (C23), and heavy (C40) compression.
- **Celeb-DF v2**: A high-visual-quality deepfake dataset containing 590 real YouTube videos of celebrities and 5,639 synthesized deepfakes generated using advanced autoencoder pipelines with minimized boundary artifacts. Serves as a rigorous cross-dataset generalization benchmark.
- **FakeAVCeleb (FAVC)**: A multimodal audiovisual deepfake benchmark containing 21,566 video clips. It integrates face-swapping (FSGAN), lip-sync generation (Wav2Lip), and neural voice cloning (RTVC), enabling isolated perioral and audio-visual synchronization evaluations.
- **ASVspoof**: Automatic Speaker Verification Spoofing and Countermeasures benchmark specializing in synthetic speech, voice conversion, and replay attack detection.

## Multi-Dataset Generalization & Evaluation Protocol
- **Generalization Challenges**: Deepfake detectors evaluated purely in-distribution often overfit to specific dataset compression profiles or post-processing artifacts, suffering up to 30–50% AUC degradation on unseen generators.
- **Multi-Dataset Balanced Training**: Training across heterogeneous corpora (e.g., FF++ combined with Celeb-DF v2) prevents the network from latching onto dataset-specific spurious shortcuts.
- **Strict Identity-Disjoint Splits**: To ensure valid evidentiary standards, no person's identity present in the training fold may ever appear in validation or testing folds. Identity leakage produces artificially inflated accuracy metrics that do not reflect operational forensic conditions.
