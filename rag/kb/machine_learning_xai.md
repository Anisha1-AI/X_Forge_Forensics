# Machine Learning Architectures & Explainable AI (XAI) in Forensics

## Detection Architectures
- **Convolutional Neural Networks (CNN)**: EfficientNet-B0 serves as a lightweight, highly optimized backbone scaled through compound coefficient balancing of depth, width, and resolution. Used for spatial feature extraction on facial crops and perioral ROIs.
- **Face Detection (MTCNN)**: Multi-Task Cascaded Convolutional Networks detect face bounding boxes and 5 key facial landmarks (left eye, right eye, nose, left mouth corner, right mouth corner) with scale invariance and robust alignment margin ($1.3\times$).
- **Recurrent & Temporal Modeling (BiLSTM / BiGRU)**: Bidirectional Long Short-Term Memory networks process sequences of feature embeddings forward and backward across time. BiLSTMs detect inter-frame transition anomalies, temporal splicing, and flickering that single-frame CNNs cannot observe.
- **Conformer & Visual Speech Recognition**: Combines self-attention transformers and convolutional layers for kinematic lip reading (Auto-AVSR), transcribing phonetic tokens directly from mouth movements.

## Explainable AI & Grad-CAM Interpretability
- **Gradient-weighted Class Activation Mapping (Grad-CAM)**: Calculates the gradients of the final classification score with respect to the feature map activations of the last convolutional layer.
- **Forensic Interpretation of Saliency Maps**:
  - Genuine media typically generates diffuse, balanced activations across natural biological facial landmarks (eyes, nose, mouth structure).
  - Manipulated media concentrates intense localized activation peaks along synthetic mask boundaries, blending perimeters, perioral seams, or hair-forehead transition lines.
- **Evidentiary Value**: Saliency heatmaps do not constitute judicial proof of intentional fraud; they provide mathematically verifiable investigative leads demonstrating the visual basis of the algorithmic decision.

## Performance Metrics and Statistical Calibration
- **Precision, Recall, and F1-Score**: Precision measures the proportion of flagged deepfakes that are genuinely manipulated. Recall measures the detection system's capability to discover all manipulations without missing threats. F1 represents the harmonic mean.
- **Area Under the ROC Curve (AUC)**: Measures discrimination threshold-free performance across true positive and false positive trade-offs. AUC = 1.0 indicates perfect separation.
- **Equal Error Rate (EER)**: The operational operating point where the False Acceptance Rate (FAR) equals the False Rejection Rate (FRR).
- **Youden's J Statistic**: Calibrates operational decision thresholds ($\text{threshold}^* = \arg\max(TPR - FPR)$) to maximize detection sensitivity without inflating false alarm rates on forensic evidence.
