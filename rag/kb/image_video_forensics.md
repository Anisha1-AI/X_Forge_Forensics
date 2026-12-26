# Image and Video Forensic Examination

## Image Forensic Artifacts & Compression Analysis
- **EXIF & Container Metadata**: Metadata analysis inspects camera make, firmware tags, quantization tables, GPS geotags, and timestamps. Manipulated media frequently exhibits missing, scrubbed, or contradictory EXIF entries.
- **JPEG Artifact Inconsistencies**: JPEG compression divides images into 8x8 pixel blocks. When an image is spliced or manipulated, the altered region often displays different Error Level Analysis (ELA) characteristics or distinct Quantization Matrix (DQT) tables compared to the authentic background.
- **Copy-Move & Splicing Forgery**: Copy-move involves cloning regions within the same frame, detectable via keypoint matching (SIFT/ORB) or block-based correlation. Splicing inserts content from an external source, leaving sharp gradient discontinuities and noise variance discrepancies across edges.
- **Noise Analysis (PRNU)**: Sensor Pattern Noise (Photo-Response Non-Uniformity) acts as an optical fingerprint for digital camera sensors. Irregular PRNU patterns indicate localized pixel synthesis or multi-source composition.

## Video Forensics & Temporal Manipulation
- **Inter-Frame Compression & GOP Structure**: Digital video relies on temporal compression using Group of Pictures (I-frames, P-frames, B-frames). Splice and reenactment deepfakes frequently cause motion vector anomalies, broken macroblock structures, or unnatural bit-rate distribution spikes.
- **Facial Landmark Temporal Jitter**: While individual synthetic frames may appear visually coherent, frame-by-frame deepfake generators suffer from inter-frame landmark instability. Temporal micro-jitter in facial contour points (jawline, eyelids, nose bridge) serves as a key indicator of algorithmic generation.
- **Frame Rate & Container Mismatch**: Synthetic video generation often outputs at nominal frame rates (e.g., 25 or 30 fps) without proper variable frame rate (VFR) timestamps or audio-clock sync tags, causing subtle container drift and audio-visual misalignment over extended durations.
