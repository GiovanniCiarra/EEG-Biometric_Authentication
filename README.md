# EEG-Based Biometric Authentication System 🧠🔐

### Bachelor's Thesis in Computer Science – Grade: 110/110 cum laude

This project explores the feasibility of using electroencephalographic (EEG) signals as a biometric trait for user authentication, leveraging the **BED (Biometrics EEG Dataset)** dataset and **Deep Learning** techniques.

## 🚀 Overview

The system implements a authentication pipeline based on the **Resting State (Eyes Closed)** protocol. It transforms raw EEG data into robust biometric templates using a specialized Convolutional Neural Network (EEGNet).

## 🛠 Methodology & Pipeline

1. **Data Selection:** Focused on the **Resting State Eyes Closed** protocol from the BED dataset to minimize artifacts and ensure signal stability.
2. **Signal Preprocessing**: HAPPE-like preprocessing.
3. **Feature Extraction (EEGNet):**
   - Utilized a **Cross-Session** scenario (Training: Sessions 1 & 2 | Testing: Session 3).
   - Trained **EEGNet** model to generate high-dimensional **embeddings** from EEG time windows.
4. **Template Construction:** User templates were created by averaging/aggregating multiple embeddings from Session 1.
5. **Authentication Logic:**
   - Decision-making is based on the cosine similarity between the stored template and incoming Session 3 samples.
   - The **Decision Threshold** was dynamically optimized based on the **Equal Error Rate (EER)**.

## 🔬 Experimental Analysis

I conducted extensive testing to evaluate how different hyperparameters affect system performance:

- **Window Length:** Analysis of various temporal window sizes for EEG segmentation.
- **Template Density:** Evaluated the trade-off between the number of windows used for enrollment/test vs. authentication accuracy.

## 🛠 Tech Stack

- **Language:** Python
- **Deep Learning:** PyTorch
- **Signal Processing:** MNE-Python
- **Metrics:** EER (Equal Error Rate), FAR (False Acceptance Rate), FRR (False Rejection Rate).

## 📁 Project Documentation

For a detailed explanation, please refer to the following documents:

- [**Full Technical Report (Bachelor's Thesis) (PDF)**](./Thesis_Final_Report.pdf)
- [**Thesis Presentation (PDF)**](./Thesis_Final_Presentation.pdf)
