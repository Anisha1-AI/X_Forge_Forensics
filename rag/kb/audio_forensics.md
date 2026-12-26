# Audio Forensics and Audio-Visual Synchronization

## Acoustic Forensics & Synthetic Speech Analysis
- **Spectrogram & Spectral Distribution**: Fourier-transformed audio displays frequency energy over time. Neural text-to-speech (TTS) and voice cloning models often display distinct high-frequency cutoffs (e.g., sharp cutoffs above 8 kHz or 12 kHz), robotic phase inconsistencies, and unnatural absence of room reverberation or ambient environmental room tone.
- **Mel-Frequency Cepstral Coefficients (MFCC)**: MFCCs approximate human auditory perception. Acoustic biometric analysis measures pitch track contours, formants (F1-F4), and fundamental frequency (F0) harmonics to differentiate biological vocal cords from neural vocoders (e.g., HiFi-GAN, WaveGlow).
- **Audio Splicing and Replay Attacks**: Splice points create localized phase discontinuity, abrupt background noise changes, or non-natural pauses. Replay attacks can be detected through secondary microphone impulse responses and acoustic transfer function degradation.

## Audio-Visual Synchronization & Phoneme-Viseme Alignment
- **Semantic Cross-Modal Triangulation**: In genuine human speech, vocal tract acoustic emissions strictly correlate with the kinematic positions of the lips, tongue, and jaw.
- **Normalized Edit Distance (NED)**: Evaluates semantic divergence between visual speech recognition (Auto-AVSR lip reading) and acoustic automatic speech recognition (Whisper transcription). A Normalized Edit Distance (NED) exceeding 0.40–0.60 indicates strong probability of speech dubbing, audio substitution, or perioral video manipulation.
- **Word Error Rate (WER) & Character Error Rate (CER)**: Serve as secondary acoustic-visual cross-checking metrics. In genuine recordings, lip and acoustic transcriptions track within expected recognition margins, whereas desynchronized or swapped audio yields pronounced character-level divergence.
