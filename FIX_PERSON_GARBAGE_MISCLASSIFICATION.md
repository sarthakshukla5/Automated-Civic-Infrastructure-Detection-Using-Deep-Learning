# Addressing Human / Person Misclassification as Garbage in Samadhan Setu CNN

## 1. Executive Summary & Problem Diagnosis

### 1.1 Why Does This Happen?
When an image of a person (selfie, portrait, pedestrian, or face) is passed to the current MobileNetV2 model, it is frequently classified as **`garbage`** with high confidence. This is a well-documented phenomenon in deep learning known as **Out-Of-Distribution (OOD) False Overconfidence**.

The root causes in the current architecture are:

1. **Closed-World Softmax Normalization**:
   In `ml/train_cnn.py`, the final output layer is:
   $$\text{Dense}(3, \text{activation}='softmax')$$
   Softmax normalizes raw output logits into a probability distribution where the sum must strictly equal 1.0:
   $$\sum_{i=1}^{3} P(y = i \mid x) = 1.0$$
   Because the model is forced to choose between `pothole`, `garbage`, and `other`, it **cannot say "none of the above"**. Even when presented with an image completely foreign to its training domain, it will assign probabilities among the 3 classes.

2. **Embedding Space Geometry & Feature Proximity**:
   - MobileNetV2 uses depthwise separable convolutions that extract edge orientations, localized color distributions, and texture frequencies.
   - In your training dataset:
     - `pothole`: Dominated by dark, low-frequency, concave elliptical textures on uniform grey/black asphalt.
     - `other`: Currently built from clean road surfaces and empty landscapes/buildings (`train-scene classification`), which feature uniform horizon lines, asphalt, or sky.
     - `garbage`: Composed of highly diverse, high-frequency, colorful, organic, and irregular objects (fabrics, plastic wrappers, colored containers, paper, disordered clutter).
   - Human beings wear colorful clothing, have organic skin tones, hair textures, and varied backgrounds. **In feature embedding space, a human in clothing is mathematically orders of magnitude closer to the heterogeneous texture cluster of `garbage` than to the monotonous grey plane of `pothole` or empty road `other`**.

3. **Zero Representation in the Negative (`other`) Class**:
   Examining `ml/prepare_data.py`:
   ```python
   # Current negative sampling in prepare_data.py:
   half_other = args.per_class // 2
   n_nor = copy_clean_images(normal_files, dest_root / "other", half_other, "nor", rng) # clean roads
   n_sce = copy_clean_images(scene_files, dest_root / "other", args.per_class - n_nor, "sce", rng) # scenes
   ```
   The `other` class contains **zero images of human beings, faces, selfies, portraits, or indoor office environments**. Because the model was never penalized for mistaking a human for garbage during backpropagation, it never learned feature representations to discriminate humans into `other`.

---

## 2. Recommended Solution Methods

Below are 5 concrete methods, ranked from the most straightforward and effective for your current setup to industry-grade production architectures.

---

### Method 1: Curating & Augmenting the Negative (`other`) Training Class (Most Direct ML Solution)

#### Concept
Instead of restricting `other` to clean roads and landscapes, explicitly transform `other` into a **"Civic Non-Issue / Spam Filter"** containing negative samples that real citizens might submit.

#### Recommended Dataset Composition for `ml/data/other/`
To prevent the model from assigning human images to garbage, 25–30% of the `other` dataset should consist of people and faces:

| Category in `other/` | Sample Count | Description / Sources |
|---|---|---|
| **Human Portraits & Faces** | 75 – 100 | Single faces, portraits, selfies (e.g. from LFW, CelebA, or Kaggle human faces). |
| **Pedestrians & Crowds** | 50 – 75 | People walking on streets, sidewalks, markets (from COCO `person` class). |
| **Clean Roads & Pavements** | 100 – 150 | Clean asphalt, smooth concrete, marked crosswalks. |
| **Indoor & Irrelevant Objects** | 50 – 75 | Rooms, furniture, vehicles, animals, paper documents, screenshots. |

#### Implementation Outline (Conceptual)
In `prepare_data.py`, expand the data gathering step:
```python
# Conceptual data loading enhancement:
people_files = collect_images(src_root / "people_and_faces")
clean_road_files = collect_images(src_root / "normal")
scene_files = collect_images(src_root / "train-scene classification")

# Distribute negative class evenly
n_people = copy_clean_images(people_files, dest_root / "other", 80, "person", rng)
n_nor    = copy_clean_images(clean_road_files, dest_root / "other", 120, "nor", rng)
n_sce    = copy_clean_images(scene_files, dest_root / "other", 100, "sce", rng)
```
When retrained, MobileNetV2's backpropagation will penalize activations for human features on the `garbage` output node, pushing human feature embeddings firmly into the `other` node.

---

### Method 2: Two-Stage Guardrail / Pre-Filter Pipeline (Zero Retraining Required)

#### Concept
Before feeding an uploaded image to the civic CNN, pass it through an ultra-lightweight **Person / Face Detection Guardrail**. If a human face or body dominates the foreground, immediately reject it with an explanatory message:
> *"The uploaded image appears to contain a person or portrait rather than public infrastructure damage. Please capture a clear photo of the civic issue."*

```
Citizen Image Upload
        │
        ▼
[Stage 1: Pre-Filter] ──(Face / Person Detected > 30% area)──► Reject / Return "Spam/Portrait"
        │ (No dominating human)
        ▼
[Stage 2: MobileNetV2 CNN] ──► Classify: Pothole / Garbage / Other
```

#### Technical Approaches for Stage 1:

1. **OpenCV Haar Cascade (CPU-only, ~10ms execution)**:
   ```python
   # Conceptual detector check:
   import cv2

   face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.py')
   img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
   faces = face_cascade.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5)

   if len(faces) > 0:
       # Face detected: flag as non-civic without querying CNN
       return {"isValidCivicIssue": False, "reason": "Human presence detected"}
   ```

2. **MediaPipe Face / Pose Detection (Google)**:
   - Runs in < 15ms in pure Python or even directly in the browser via JavaScript (`@mediapipe/face_detection`).
   - If a citizen uploads a selfie, the browser itself can catch it instantly before uploading it to the backend.

3. **YOLOv8-nano Pre-trained on COCO**:
   - COCO class 0 is `person`.
   - If `person` bounding box confidence is > 0.60 and covers more than 30% of the image bounding box area, reject as personal photograph.

---

### Method 3: Independent Sigmoid (One-vs-Rest) Output Layer Instead of Softmax

#### Concept
Softmax enforces competition between classes. By replacing Softmax with **independent Sigmoid activations**, each class prediction becomes an independent binary test:
- *"Is there a pothole? Yes/No ($P_1 \in [0, 1]$)"*
- *"Is there garbage? Yes/No ($P_2 \in [0, 1]$)"*

```
              ┌── Sigmoid ──► P(pothole) >= 0.65 ?
Image ──► CNN ┼── Sigmoid ──► P(garbage) >= 0.65 ?
              └── (If neither passes threshold -> Automatically OUT-OF-DISTRIBUTION)
```

#### Mathematical Formulation
Replace the multi-class categorical cross-entropy with binary cross-entropy on each output node:
$$\mathcal{L} = -\sum_{c \in \{\text{pothole}, \text{garbage}\}} \left[ y_c \log(\hat{y}_c) + (1 - y_c) \log(1 - \hat{y}_c) \right]$$

#### Why This Fixes Person Misclassification:
When a person's photo is input:
- The network computes low raw logit values for both `pothole` ($z_{\text{pot}} = -2.8$) and `garbage` ($z_{\text{gar}} = -1.9$).
- $\sigma(-2.8) = 0.05$ (5% pothole)
- $\sigma(-1.9) = 0.13$ (13% garbage)
- Under Softmax, these two negative logits would normalize against each other and potentially produce a 70%+ score for garbage! Under Sigmoid, both are below 0.50, and the system cleanly outputs **"No civic damage detected (OOD rejection)"**.

---

### Method 4: Out-Of-Distribution (OOD) Detection & Energy-Based Thresholding

#### Concept
Deep neural networks with ReLU activations produce unbounded logits $z_k(x)$ that grow larger for inputs with high overall activation intensity. Instead of trusting Softmax probabilities, compute an **Energy Score** or **Entropy Metric**.

#### 1. Shannon Entropy Rejection:
For a 3-class probability vector $p = [p_1, p_2, p_3]$:
$$H(p) = -\sum_{i=1}^{3} p_i \ln(p_i)$$
- High confidence on a genuine pothole: $p = [0.02, 0.03, 0.95] \implies H(p) \approx 0.23$ (low entropy).
- Ambiguous OOD input (person): Probabilities are spread out or volatile: $p = [0.45, 0.40, 0.15] \implies H(p) \approx 1.02$ (high entropy).
- If entropy $H(p) > 0.70$, classify as ambiguous / unverified.

#### 2. Energy-Based OOD Score (Liu et al., NeurIPS 2020):
$$E(x; f) = -T \cdot \ln \sum_{i=1}^{K} e^{z_i(x) / T}$$
Inputs with higher free energy $E(x)$ than a calibrated threshold $\tau_{\text{energy}}$ are rejected as out-of-distribution before classification decisions are accepted.

---

### Method 5: Multi-Modal LLM Validation Fallback (Gemini Vision)

#### Concept
In Samadhan Setu, the Gemini multimodal API is already integrated into the application stack (`server/modules/ai/`). You can use a dual-stage cooperative architecture:

1. **MobileNetV2 CNN (Fast Edge Classifier)**:
   - Takes 25ms to classify.
   - If confidence is high (> 85%) and predicted as `pothole`, accept immediately.
2. **Gemini Vision (Semantic Sanity Check for Edge Cases)**:
   - When the CNN predicts `garbage` with moderate confidence (60% – 85%), or when the image is submitted through the verification portal, send a fast lightweight prompt to Gemini:
     ```json
     {
       "prompt": "Inspect this image. Does it contain municipal garbage/waste in a public area, or does it contain a person/selfie/indoor scene? Reply with JSON: {\"is_civic_garbage\": true/false, \"contains_person\": true/false}"
     }
     ```
   - This prevents embarrassing false positives where citizens or authority inspectors see people labeled as garbage in report cards.

---

### Method 6: Object Detection (YOLOv8-nano) vs. Whole-Image Classification (Long-term Upgrade)

#### Why Whole-Image Classification is Inherently Vulnerable:
- Whole-image classifiers assume the **entire 224×224 frame belongs to one label**.
- If a person is standing next to a pile of garbage on the street, or walking across a pothole, a classification CNN struggles because it must choose whether the image is a person or a pothole.
- **Object Detection (e.g., YOLOv8-nano or Faster R-CNN)** detects localized bounding boxes:
  - Bounding Box 1: `pothole` (coords: [120, 45, 300, 200], conf: 0.92)
  - Bounding Box 2: `person` (coords: [10, 80, 150, 400], conf: 0.88)
- The application logic simply checks:
  *"Is there at least one bounding box belonging to `pothole` or `garbage`? If yes, route to department; ignore any detected `person` boxes."*

---

## 3. Comparison & Trade-off Matrix

| Method | Implementation Effort | Requires Retraining? | Compute / Latency Overhead | Effectiveness Against Human Misclassification |
|---|---|---|---|---|
| **Method 1: Dataset Augmentation (`other`)** | Low (Add ~150 person images & rerun `train_cnn.py`) | **Yes** | **Zero runtime overhead** (~25ms) | ⭐⭐⭐⭐⭐ (Solves root cause in CNN weights) |
| **Method 2: Face / Person Pre-Filter Gate** | Very Low (10-line OpenCV or MediaPipe check) | **No** | +10ms CPU latency | ⭐⭐⭐⭐⭐ (Immediately eliminates faces/selfies) |
| **Method 3: Multi-Label Sigmoid Loss** | Medium (Modify loss & threshold logic) | **Yes** | **Zero runtime overhead** | ⭐⭐⭐⭐ (Eliminates forced softmax winner) |
| **Method 4: Entropy / OOD Thresholding** | Low (Math calculation on raw prediction output) | **No** | <1ms overhead | ⭐⭐⭐ (Flags uncertain images, but may pass high-confidence false positives) |
| **Method 5: Gemini Multimodal Check** | Low (Utilizes existing Gemini client) | **No** | +400ms API call | ⭐⭐⭐⭐ (Very accurate, but requires internet/API quota) |
| **Method 6: Transition to YOLOv8 Detection** | High (Requires bounding box annotations) | **Yes** (New model) | +20ms inference | ⭐⭐⭐⭐⭐ (Ideal architectural end-state for civic tech) |

---

## 4. Recommended Action Plan for Your College Project

If you need to fix this cleanly and explain it to your professors or evaluators:

1. **Immediate Practical Fix (No Model Retraining)**:
   - Implement **Method 2** (Lightweight Face / Person detector in the pre-processing pipeline): If a face is detected with high confidence, set `predictedClass = "other"` and return `"Spam/Person photo rejected"`.

2. **Core ML Rigor (For College Report & Model Performance)**:
   - Implement **Method 1**: Add 100 images of people, selfies, and pedestrians into `ml/data/other/`, then run:
     ```bash
     python ml/train_cnn.py
     ```
   - In your college project viva / presentation, highlight this as:
     > *"We identified an Out-Of-Distribution (OOD) vulnerability where the negative class lacked human representation, causing human textures to map onto the heterogeneous garbage feature space. We resolved this via targeted negative class data augmentation and dual-stage person-gating."*
   - This demonstrates advanced machine learning understanding: handling class imbalance, OOD detection, and real-world failure mode mitigation.
