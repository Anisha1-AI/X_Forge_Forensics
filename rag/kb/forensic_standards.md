# Forensic Guidelines for Digital Video & Facial Authenticity

## SWGDE & ENFSI Standards Overview
Scientific Working Group on Digital Evidence (SWGDE) and the European Network of Forensic Science Institutes (ENFSI) establish standards for handling and examining digital video evidence:
- **Chain of Custody & Preservation**: Cryptographic hashing (SHA-256) must be captured immediately upon ingestion to verify bit-level integrity throughout analysis.
- **Explainability & Verification**: Algorithmic decisions must provide auditable, visual, and mathematical explanations rather than uninterpretable black-box classifications.
- **Separation of Fact and Opinion**: Automated detectors estimate statistical manipulation likelihood; findings must clearly separate observed anomalies from ultimate contextual conclusions.

## Visual Facial Manipulation Indicators
- **Boundary Inconsistencies & Blending Artifacts**: Deepfake face replacement pipelines (e.g. DeepFaceLab, FaceSwap) paste synthesized facial masks onto donor bodies, introducing localized color gradient shifts, unnatural edge sharpening, or spectral frequency mismatches around the jawline and forehead perimeter.
- **Temporal Inconsistency & Jitter**: Inter-frame landmark stability anomalies often arise due to frame-by-frame independent GAN or diffusion generation.
- **Saliency Interpretation (Grad-CAM)**: Activation maps highlight convolutional regions that contributed most significantly to the manipulation verdict. High saliency clustered tightly around facial boundaries or internal facial features indicates model attention on synthesis boundaries.

## Perioral & Speech Synthesis Manipulation (Wav2Lip & Talking Heads)
- **Mouth Specialist Sensitivity**: Lip-sync generators modify only perioral/mouth pixels while leaving the upper face untouched. Models focused on full-face context can suffer sensitivity degradation against isolated mouth edits.
- **Phoneme-Viseme Semantic Mismatch**: Visual speech recognition (Auto-AVSR) reads phonetic visemes from mouth kinematics, while acoustic speech models (Whisper) transcribe spoken audio. A substantial divergence (Normalized Edit Distance > 0.40) between acoustic transcription and visual transcription constitutes strong evidence of audio dubbing or lip manipulation.

## Technical Caveats & Limitations
- **Compression Artifacts**: Severe video re-compression, spatial downsampling, or multi-generation encoding can introduce macroblocking and high-frequency loss that degrades detection confidence.
- **Lighting & Occlusions**: Extreme non-uniform illumination or physical occlusions (hands, microphones) across the face can reduce landmark tracking accuracy.
