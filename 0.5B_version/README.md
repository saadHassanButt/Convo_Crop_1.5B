# 🌾 Convo Crop  
### A Vision-Language Model for Interactive Rice Disease Diagnosis

**Convo Crop** is a domain-specific Vision-Language Model (VLM) designed for **interactive rice disease diagnosis**.  
The system combines **computer vision** and **natural language reasoning** to move beyond static image classification and enable **conversational, explainable, and expert-aligned crop health analysis**.

Convo Crop is developed as an academic and applied research project at **Bahria University Islamabad**, with expert collaboration from the **National Center of Artificial Intelligence (NCAI)**.

---

## 🧠 Motivation

Most existing crop disease detection systems rely on convolutional neural networks that output a single label with limited interpretability.  
While accurate, these systems lack reasoning, interactivity.

**Convo Crop addresses this gap** by introducing a vision-language framework that can:

- Diagnose rice diseases from leaf images  
- Explain visual symptoms in natural language  
- Align responses with domain knowledge rather than generic descriptions  

---

## 🚀 Key Capabilities

- **Vision-Language Fusion**  
  Joint reasoning over visual features and textual disease knowledge using a hybrid VLM architecture.

- **Rice Disease Diagnosis**  
  Focused on major rice leaf diseases including Blast, Bacterial Blight, and Brown Spot.

- **Conversational Interaction**  
  Users can ask image-grounded open ended questions such as
  *what do you see in this image?*
  *Why does this look like blast?*  
  *Is this disease severe?*  

- **Explainable Predictions**  
  Generates structured, human-readable explanations grounded in visible symptoms.

- **Expert-Aligned Knowledge**  
  Disease descriptions and reasoning are curated and validated using expert-reviewed sources.

---

## 🧬 Methodology Overview

### 1. Dataset Preparation
- Rice leaf images collected from Roboflow 
- Total rice images: **3,048**  
- Image-text pairs constructed for disease-aware vision-language training

### 2. Model Architecture
- **Vision Encoder**  
  FastVit HD  

- **Language Decoder**  
 0.5B parameter transformer based language decoder

- **Multimodal Alignment**  
  Visual embeddings are aligned with disease-specific textual prompts for grounded reasoning

### 3. Training and Evaluation
- Zero-shot and fine-tuned evaluation settings    

- Evaluation focuses on  
  - Diagnostic correctness  
  - Explanation quality  
  - Image-grounded reasoning  
 

### 4. Deployment
- Deployment strategy is under active development  
- Targeting lightweight and mobile-compatible inference

---

## 🛠️ Tech Stack

- **Modeling**: FastVLM  
- **Data Handling**: Roboflow, custom annotation pipelines  
- **Image Processing**: OpenCV  
- **Visualization**: Matplotlib  
- **Frameworks and Deployment**: To be finalized  

---

## 📊 Research Context

Convo Crop builds upon and extends recent work in agricultural vision-language modeling, including:

- *Visual Language Model for Wheat Disease Diagnosis in the Wild (WDLM)*  
- *Self-Consistency in Vision-Language Models for Precision Agriculture*  
- *Transfer Learning and Vision Transformers for Plant Disease Classification*  

Unlike prior work, Convo Crop emphasizes **interactive diagnosis**, and **domain-aligned explanations** rather than single-shot predictions.

---

## 👥 Team

**Convo Crop – Bahria University Islamabad**

- **Supervisor**  
  Dr. Muhammad Asfand-e-Yar  

- **Co-Supervisor**  
  Engr. Anwar Iqbal Sanjrani  

- **Developers**  
  - Qurat-ul-Ain Fatima  
  - Saad Hassan Butt  

---


---

## 📬 Contact

For research collaboration or queries:

- quratulain.fatima121@gmail.com  
- saadbutt4597@gmail.com  
- anwar.iqbal@ncai.nust.edu.pk  
- asfandeyar.buic@bahria.edu.pk  

🌐 https://www.bahria.edu.pk

---

⭐ If you find this project useful, consider giving it a star.


## 🧾 Citation

If you use this work in your research, please cite:

