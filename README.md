# CiviSense AI — Automated Civic Infrastructure Detection Using Deep Learning

**CiviSense AI** is an enterprise-grade Smart City civic grievance management platform powered by a transfer-learned MobileNetV2 Convolutional Neural Network (CNN). The system automatically audits, verifies, and triages citizen-submitted street imagery (potholes and garbage), filters out irrelevant or spam uploads, and routes authenticated grievances directly to the designated municipal authorities with end-to-end SLA tracking.

---

## Table of Contents
- [Overview](#overview)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [Model Performance](#model-performance)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Quickstart Walkthrough](#quickstart-walkthrough)
- [API Overview](#api-overview)
- [Security & Access Control](#security--access-control)
- [Testing](#testing)
- [Limitations](#limitations)
- [Roadmap & Future Scope](#roadmap--future-scope)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Overview

Municipal complaint portals depend on manual triage, so complaints get misrouted, duplicated, or flooded with irrelevant photos. This project connects a trained deep learning classifier to a full civic-grievance workflow:

1. A citizen uploads a street photo (with GPS location).
2. The CNN classifies it as `pothole`, `garbage`, or `other`.
3. Non-civic or low-confidence images (`other`, or confidence < 60%) are flagged as spam.
4. Verified issues are auto-routed to the Roads or Sanitation department, checked for nearby duplicates (within 500 m), and tracked through an SLA-driven ticket lifecycle.
5. Administrators see live SLA health alongside the model's accuracy metrics.

---

## Key Features

### Deep learning
- MobileNetV2 transfer learning (ImageNet weights) in TensorFlow/Keras
- Balanced 3-class dataset: 300 pothole, 300 garbage, 300 other images
- 60% softmax confidence gate for spam rejection
- Persistent Python inference worker (`stdin` / `stdout`) that avoids per-request cold starts

### Citizen portal
- Guided 6-step complaint filing
- English / Hindi interface, voice-to-text dictation
- GPS auto-fill and Leaflet map pinning
- Haversine-based duplicate detection within 500 m ("+1 I'm Affected")
- Printable tracking receipt with reference ID (`SS-YYYY-NNNNNN`)
- PWA support with offline complaint queuing

### Officer and admin tools
- Hierarchical role-based access control (Ward, Zone, Department, System)
- Deterministic ticket state machine with mandatory completion-photo proof
- 4-level SLA escalation engine
- Immutable audit logs and live Server-Sent Events feed
- Admin dashboard showing CNN accuracy, per-class metrics, confusion matrix and training curves

---

## How It Works

```text
Citizen Photo + GPS │ ▼ Magic-byte validation → EXIF fix → RGB 224 × 224
MobileNetV2 CNN → softmax over {garbage, other, pothole} │ ▼ Confidence ≥ 0.60 and
class ≠ "other"? ├── yes → Auto-route to department → 500 m duplicate check →
create ticket → SLA clock + escalation └── no → Flag as spam / ask for a clearer
photo
```

| Predicted class | Condition | Outcome | Department | Priority / SLA |
| :--- | :--- | :--- | :--- | :--- |
| `pothole` | $\ge 0.60$ | Verified | Roads & Infrastructure | High (24 h) |
| `garbage` | $\ge 0.60$ | Verified | Sanitation & Solid Waste | Medium (48 h) |
| `other` | any | Rejected | — | — |
| `pothole` / `garbage` | $< 0.60$ | Rejected (low confidence) | — | — |

---

## Model Performance

Evaluated on a 20% validation split (180 images, seed 42), 6 epochs, Adam (1e-3), batch size 32.

| Metric | Value |
| :--- | :--- |
| Training accuracy | 97.9% |
| Validation accuracy | 97.2% |
| Pothole recall | 100.0% |
| "Other" precision | 100.0% |

| Class | Precision | Recall | F1 | Support |
| :--- | :--- | :--- | :--- | :--- |
| `garbage` | 98.4% | 98.4% | 98.4% | 61 |
| `other` | 100.0% | 93.5% | 96.7% | 62 |
| `pothole` | 93.4% | 100.0% | 96.6% | 57 |

#### Confusion matrix (rows = actual, columns = predicted):

| Actual \ Predicted | garbage | other | pothole |
| :--- | :--- | :--- | :--- |
| **garbage** | 60 | 0 | 1 |
| **other** | 1 | 58 | 3 |
| **pothole** | 0 | 0 | 57 |

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Deep learning** | Python, TensorFlow / Keras, Pillow, NumPy, Scikit-Learn, Matplotlib |
| **Backend** | Node.js, Express, TypeScript, Zod, Multer |
| **Frontend** | React, Vite, Tailwind CSS, Leaflet |
| **Database** | PostgreSQL (Supabase) with Prisma ORM |
| **Security** | Argon2id, TOTP 2FA (OTPLib), Helmet, rate limiting, CSRF tokens |

---

## Project Structure

| Path | Description |
| :--- | :--- |
| `ml/` | Machine learning pipeline |
| &nbsp;&nbsp;&nbsp;&nbsp;`prepare_data.py` | Builds the balanced 3-class dataset |
| &nbsp;&nbsp;&nbsp;&nbsp;`train_cnn.py` | Trains and evaluates MobileNetV2 |
| &nbsp;&nbsp;&nbsp;&nbsp;`cnn_worker.py` | Persistent inference worker |
| &nbsp;&nbsp;&nbsp;&nbsp;`data/` | Curated images (generated, not committed) |
| &nbsp;&nbsp;&nbsp;&nbsp;`artifacts/` | `model.keras`, `metrics.json`, plots (generated) |
| `server/` | Express + TypeScript backend |
| &nbsp;&nbsp;&nbsp;&nbsp;`modules/ai/` | CNN service and threshold gate |
| &nbsp;&nbsp;&nbsp;&nbsp;`modules/tickets/` | Ticket state machine |
| &nbsp;&nbsp;&nbsp;&nbsp;`modules/escalation/` | SLA engine |
| &nbsp;&nbsp;&nbsp;&nbsp;`modules/authority/` | RBAC |
| &nbsp;&nbsp;&nbsp;&nbsp;`tests/` | Unit test suites |
| `prisma/` | `schema.prisma` and seed script |
| `src/` | React frontend |

---

## Getting Started

### Prerequisites
- Node.js 22 or newer
- Python 3.9 or newer, with `tensorflow`, `pillow`, `numpy`, `scikit-learn` and `matplotlib` (a virtual environment is recommended)
- A PostgreSQL database (a free Supabase project works)

### 1. Clone and install
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
npm install
```

### 2. Configure the environment
Create a `.env` file in the project root:
```env
DATABASE_URL="postgresql://..."
DIRECT_URL="postgresql://..."
```
Check the repository's environment template for any additional variables.

### 3. Set up the database
```bash
npx prisma generate
npx prisma db push
npx tsx prisma/seed.ts
```

### 4. Prepare the dataset and train the model
The dataset is not included in this repository. Download the source datasets from Kaggle and arrange them in one folder with these subfolders:
```text
potholes/
Garbage_Classification/
normal/
train-scene classification/
```

Then run:
```bash
python ml/prepare_data.py --source "/path/to/your/dataset" --per-class 300
python ml/train_cnn.py
```

Training writes `model.keras`, `class_names.json`, `metrics.json`, `results.txt` and `training_plot.png` into `ml/artifacts/`.

If your Python virtual environment is not in the project folder, set `CNN_PYTHON_BIN` to the Python executable so the backend can launch the worker.

### 5. Run the app
```bash
npm run dev
```
Open `http://localhost:3000`.

---

## Quickstart Walkthrough

- **Citizen Workflow**: Navigate to **Raise a Complaint** → **Scan Issue Photo** → upload a street photo (e.g. pothole or garbage) to test automated deep learning verification and departmental routing. Non-civic or low-confidence imagery is automatically intercepted by the confidence threshold gate. Progressing through steps 2–6 registers the grievance, assigns an SLA deadline, and generates a printable tracking slip (default verification OTP is `2026` for development/staging environments).
- **Operations & Admin Portal**: Open the role selector and switch to **Super Admin (All Wards)** or a specific **Dept Admin** / **Field Officer** view to review the live CNN analytics dashboard (accuracy, per-class metrics, confusion matrix, loss curves), monitor active SLA clocks, dispatch teams, or claim work orders.

---

## API Overview

| Area | Endpoint | Purpose |
| :--- | :--- | :--- |
| **CNN vision** | `POST /api/ai/classify-image` | Classify an image and return routing suggestion |
| **CNN analytics** | `GET /api/ai/cnn-metrics`<br>`GET /api/ai/cnn-plot` | Model metrics and training plot |
| **Public filing** | `POST /api/public/complaints`<br>`GET /api/public/nearby` | Create a ticket, 500 m duplicate lookup |
| **Tracking** | `GET /api/public/track/ref/:ref`<br>`POST /api/public/verify/:token` | Track a ticket, confirm or reopen |
| **Authority** | `POST /api/authority/login`<br>`GET /api/admin/audit-logs` | Login (Argon2id + TOTP) and audit logs |
| **System** | `GET /api/events`<br>`GET /healthz`<br>`GET /readyz` | SSE stream and health probes |

---

## Security & Access Control

- Uploads are checked by magic bytes (JPEG/PNG/WebP) before reaching the model
- Citizen phone numbers are encrypted with AES-256-GCM and looked up via keyed HMAC hashes
- Authority accounts use Argon2id hashing, TOTP 2FA, CSRF tokens and Helmet headers
- Rate limiting: 200 requests / 15 min globally, 30 POST requests / 15 min on AI endpoints
- Ticket updates use optimistic concurrency (`version` field)
- RBAC scopes: Ward → Zone → Department → District/System

---

## Testing

```bash
npm run lint    # TypeScript type check
npm run build   # Vite production build
npm test        # 5 backend suites, 29 assertions
```

The suites cover escalation, broadcast, WhatsApp messaging, hardening and CNN verification. The CNN suite checks the threshold gate without needing TensorFlow installed.

---

## Limitations

- The CNN covers only `pothole`, `garbage` and `other`; other complaint categories (streetlights, water leaks) rely on manual category selection
- Part of the garbage training data is close-up item photos, which can lower confidence on distant street-level shots
- The model gives image-level labels, not bounding boxes

---

## Roadmap & Future Scope

- Extend the classifier to streetlights, open manholes, waterlogging and fallen trees
- Add YOLO-based localization to estimate pothole size and severity
- Fine-tune on real street-level garbage photos in varied weather and lighting
- Export to ONNX for native Node.js inference and ingest CCTV feeds

---

## Acknowledgements

- The dataset curation, MobileNetV2 training and evaluation, inference worker, confidence-gated routing, ticketing, RBAC, SLA workflows, and analytics dashboard were developed for this civic grievance platform.
- Training images come from publicly available Kaggle datasets (pothole, garbage classification, clean-road and scene images).
- MobileNetV2: Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018.

---

## License

This project is licensed under the MIT License — see the `LICENSE` file for details.
