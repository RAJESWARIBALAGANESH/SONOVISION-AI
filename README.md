# Multimodal Fetal Anomaly Detection & Chromosomal Aneuploidy Screening System

**Live Demo:** [https://sono-vision-diagnostics.ai.studio/](https://sono-vision-diagnostics.ai.studio/)

An individual clinical decision support prototype I built to explore multimodal prenatal screening by combining fetal ultrasound plane classification, Grad-CAM and contour-based localization, genomic cfDNA screening (RBF-SVM with Z-score guardrails), and Gemini-assisted consultation report synthesis.

> **Disclaimer:** Screening and prototype decision-support tool only—**not** an autonomous medical diagnostic system. Positive or anomalous findings require clinician review and confirmatory diagnostic testing.

## About the Project

Obstetric ultrasound and cell-free DNA (cfDNA / NIPT) reports are often interpreted separately, leaving clinicians to correlate findings manually. This repository brings together:

* **Imaging Branch:** 8-class fetal ultrasound CNN (4 convolutional blocks with BatchNorm and MaxPool, Global Average Pooling, 424,264 parameters) paired with `tf.GradientTape` Grad-CAM overlays and OpenCV contour bounding-box localization
* **Genomic Screening Branch:** 11-feature cfDNA pipeline using median imputation, a training-fitted `StandardScaler`, an RBF-SVM (`C=1.0`, `gamma='scale'`), and Z-score thresholding (`Z > 3.0`) for T13, T18, and T21 screening
* **Multimodal Synthesis:** Structured clinical consultation report generation via Gemini (`Gemini 2.5 Flash` in the project slides)
* **Interactive Workspace:** Vite/TypeScript + `server.ts` diagnostic interface with embedded notebook viewer (`public/assets/aistudio/cnn_e8fce8d5.ipynb`), scan simulation utilities, and modular UI components

## Results & Limitations

* **Ultrasound CNN (5,271 test images; 12,400 total across train/val/test):** 84.50% test accuracy, 0.4120 test loss (example scan confidence is reported separately in the slides)
* **Genomic RBF-SVM (338 test records):** 87.57% accuracy, 0.7847 weighted precision, 0.8200 weighted F1
* **Caveats:** Imaging and genomic models were evaluated on separate datasets (accuracies are not combined), and severe class imbalance (295 euploid vs. 43 trisomy samples across subtypes) limits standalone SVM recall on rare conditions; `Z > 3.0` serves as a screening guardrail

## Future Scope

* Class-imbalance handling (such as SMOTE or Focal Loss) for minority aneuploidy classes
* 3D CNNs or Vision Transformers for cine-loop ultrasound sequences
* Low fetal-fraction flagging (`< 4%`) and native DICOM PACS / HL7 FHIR support
