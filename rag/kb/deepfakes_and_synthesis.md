# Deepfakes, Generative Synthesis, and Perioral Manipulation

## Deepfake Generation Typologies
- **Face Swapping**: Replaces the source individual's facial identity with a target identity (e.g., DeepFaceLab, FaceSwap, FSGAN, FaceShifter). Leaves blending boundary artifacts, warping boundary discontinuities, and localized resolution mismatches where the generated mask blends into the donor neck and hair.
- **Facial Reenactment**: Animates expressions, head pose, and gaze of a target person using a driving video (e.g., Face2Face, NeuralTextures). Generates synthetic artifacts primarily around eyelid dynamics, teeth texture, and facial folds.
- **Entire Face Synthesis**: Generates fully artificial non-existent human faces using Generative Adversarial Networks (StyleGAN, StyleGAN2/3) or Latent Diffusion Models (Stable Diffusion, Midjourney). Identifiable via background warping, iris pupil eccentricity anomalies, asymmetric reflections in the cornea, and hair strand incoherence.

## Perioral & Lip-Sync Manipulation (Wav2Lip & Talking Heads)
- **Isolated Perioral Modification**: Lip-sync generators such as Wav2Lip modify solely the perioral (mouth and lower jaw) region to match an arbitrary speech audio track, leaving the forehead, eyes, and background 100% authentic.
- **The Perioral Blindspot**: Full-face detection models evaluate the global facial bounding box ($224 \times 224$ px), where authentic pixels comprise over 80% of the image. Standard models often fail or drop recall to ~36% on Wav2Lip because the global signal is dominated by authentic features.
- **Mouth Specialist Architecture**: Extracting a tightly cropped $192 \times 192$ perioral Region of Interest (ROI) centered strictly on mouth landmarks enables neural networks to capture subtle blending seams, teeth blur, motion blur inconsistencies, and unnatural lip kinematics that are washed out in full-face analyses.
