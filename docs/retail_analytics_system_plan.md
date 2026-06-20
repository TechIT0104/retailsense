# RetailSense: Vision-Powered Retail CRM — Full Implementation Plan

## CONTEXT FOR LLM

You are helping build **RetailSense** — a privacy-compliant, computer-vision-powered retail analytics and customer relationship management system targeting Indian small-to-mid-size retail stores. The builder is a CS undergraduate student who wants this as a resume-worthy project that demonstrates depth across ML, system design, cloud, and DevOps. Every architectural decision must be explainable in an interview.

This document is the single source of truth. It covers everything: the product vision, the research papers to implement, the system architecture, every ML pipeline component, the database schema, the API design, the edge deployment strategy, the CRM logic, the SLM integration, the DevOps setup, and a phased implementation plan. When implementing any feature, refer back to this document for context and constraints.

---

## 1. PRODUCT VISION

RetailSense is an autonomous customer retention and store optimization engine that:

- Identifies customers visually using **cloth-invariant re-identification** (no face recognition — privacy-safe)
- Links visual identity to customer name via **POS/billing system integration** (name captured only when customer self-identifies at checkout)
- Tracks customer journeys through the store across multiple cameras
- Detects **regular customer churn** (regulars who stop coming) and alerts staff
- Notifies floor workers in real-time: "Mr. Subhas entering — daily customer, absent 2 days, usually buys eggs and milk"
- Lets workers log 1-2 line notes about customer interactions, absences, feedback
- Analyzes all store + customer data and delivers plain-language (Hinglish-ready) insights to the store owner via an **edge-deployed SLM**
- Predicts customer trajectories to recommend store layout changes
- Runs the heavy inference on **edge hardware**, only sending derived data to the cloud — bandwidth-efficient and low-latency

**What this is NOT:**
- Not a face recognition system (deliberately excluded — DPDP Act 2023 compliance, ethical reasons)
- Not a transaction/billing system (we read from POS, we don't replace it)
- Not a customer-facing app (customers don't install anything)

**Why this is impressive as a project:**
It implements three 2024-2025 research papers that have no complete open-source retail implementation, combines edge + cloud architecture, integrates an SLM for NL queries, and solves a real problem for India's 15M+ kirana and mid-size retail stores.

---

## 2. RESEARCH PAPERS TO IMPLEMENT

### Paper 1: Cloth-Changing Person Re-Identification (CORE)

**What it is:** Standard re-ID fails when a customer visits on different days wearing different clothes. Cloth-changing re-ID uses body shape, gait, and structural features rather than clothing appearance to maintain identity across visits.

**Papers to read and implement from:**
- "Attention-based Shape and Gait Representations Learning for Video-based Cloth-Changing Person Re-Identification" (2024) — https://arxiv.org/pdf/2402.03716
- "CMIED-Net: A disentangled network for clothing-change person re-identification with clothing mixing and identity enhancement" (2025) — https://www.researchgate.net/publication/395146276
- "Try Harder: Hard Sample Generation and Learning for Clothes-Changing Person Re-ID" (2025) — https://arxiv.org/pdf/2507.11119

**What to implement:**
Use CMIED-Net's disentanglement approach: separate the appearance embedding into two components — identity-related features (body shape, gait, proportions) and clothing-related features (color, texture). During re-ID, use ONLY the identity-related embedding for matching. Fine-tune on Market-1501 + PRCC (a cloth-changing dataset) datasets.

**Why this matters for the project:**
A returning customer who wore a blue shirt on Monday and a red kurta on Wednesday will be correctly identified as the same person. This is the foundational capability everything else depends on.

**Key implementation detail:**
The model outputs a 512-dimensional embedding vector per person crop. At inference time, cosine similarity between embeddings determines if two crops are the same person. Threshold tune on validation set — typically 0.7-0.8.

---

### Paper 2: Person De-Reidentification (PRIVACY LAYER)

**What it is:** A CVPR 2025 paper that defines a new problem — making a re-ID system "forget" specific persons. This is the privacy compliance layer: if a customer requests to be forgotten, the system can unlearn their identity without retraining from scratch.

**Paper:** "Person De-reidentification: A Variation-guided Identity Shift Modeling" — CVPR 2025
https://openaccess.thecvf.com/content/CVPR2025/html/Peng_Person_De-reidentification_A_Variation-guided_Identity_Shift_Modeling_CVPR_2025_paper.html

**What to implement:**
Implement the identity shift mechanism as a separate module that can be invoked via an admin API call. When triggered for a customer ID, it modifies the stored embedding such that future matches fail — without affecting other customers' embeddings.

**Why this matters:**
India's DPDP Act 2023 (Digital Personal Data Protection Act) mandates the right to erasure. This makes RetailSense legally compliant. In an interview, saying "I implemented machine unlearning for GDPR/DPDP compliance based on CVPR 2025 research" is a genuine differentiator.

---

### Paper 3: Interaction-Aware Customer Trajectory Prediction

**What it is:** A transformer-based model that predicts where a customer will move next in the store, taking into account the positions of nearby customers (social context).

**Paper:** "Interaction-aware agent-based simulation of customer trajectories in retail stores with transformer architectures" (2025)
https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12592343/

**What to implement:**
Each customer is a token. Their current position + the positions of their 2 nearest neighbors are encoded at each timestep. The transformer predicts the next N positions. Aggregate predictions across all customers to generate a "flow heatmap" that shows where customers naturally want to go vs where the current store layout forces them.

**Why this matters:**
This is the "layout recommendation" engine. If the model predicts that 80% of customers who enter the store naturally move toward the right side first, but your high-margin items are on the left, that's an actionable layout insight.

---

## 3. FULL SYSTEM ARCHITECTURE

```
┌─────────────────────────────────────────────────────────┐
│                    STORE (EDGE LAYER)                    │
│                                                          │
│  [Camera 1] [Camera 2] [Camera 3] ... [Camera N]        │
│       │           │           │                          │
│       └───────────┴───────────┘                          │
│                   │                                      │
│         [Edge Processing Unit]                           │
│         (NVIDIA Jetson Orin / powerful laptop)           │
│                                                          │
│    ┌──────────────────────────────────────┐              │
│    │  YOLOv8 Detection (per frame)        │              │
│    │  DeepSORT Tracking (per camera)      │              │
│    │  CMIED-Net Embedding Extraction      │              │
│    │  Cross-Camera Re-ID Matching         │              │
│    │  Zone Assignment                     │              │
│    │  Trajectory Recording                │              │
│    └──────────────────────────────────────┘              │
│                   │                                      │
│    ┌──────────────────────────────────────┐              │
│    │  Phi-3 Mini / Gemma 2B (SLM)        │              │
│    │  Owner NL Query Interface            │              │
│    │  Worker Alert Generation             │              │
│    └──────────────────────────────────────┘              │
│                   │                                      │
│    [Local SQLite / TimescaleDB (local)]                  │
│                   │                                      │
│    [POS System Integration]                              │
│    (reads billing data, customer names)                  │
│                                                          │
└─────────────────┬───────────────────────────────────────┘
                  │
          [MQTT / Kafka]
          (only derived data,
           no raw video)
                  │
┌─────────────────▼───────────────────────────────────────┐
│                    CLOUD LAYER (AWS)                     │
│                                                          │
│  [Kafka Consumer] → [Analytics Service]                  │
│                         │                               │
│              [TimescaleDB (cloud)]                       │
│              (time-series journey data)                  │
│                         │                               │
│  [Trajectory Prediction Service]                         │
│  (transformer model, runs on aggregated data)            │
│                         │                               │
│  [FastAPI Backend]                                       │
│  (REST + WebSocket APIs)                                 │
│                         │                               │
│  [React Dashboard]                                       │
│  (owner web interface)                                   │
│                                                          │
│  [S3] (model weights, logs, backups)                     │
│  [EC2 / ECS] (container orchestration)                   │
│  [RDS PostgreSQL] (customer identity graph, CRM data)    │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

### Why this split architecture?

**Edge handles:** Raw video processing, detection, tracking, embedding extraction, re-ID matching, SLM queries. Reason: Raw video never leaves the store (privacy + bandwidth). Latency for worker alerts must be <2 seconds — cloud round-trip is too slow.

**Cloud handles:** Historical analytics, trajectory prediction (needs aggregated data over time), owner dashboard, long-term storage, model updates. Reason: These are not real-time, can tolerate latency, need more compute than edge for batch processing.

**Data that travels to cloud:** Only derived events — "Customer #4821 entered zone B at 14:32:05, dwell time 45s" — not video frames, not embeddings.

---

## 4. ML PIPELINE — DETAILED

### 4.1 Person Detection

**Model:** YOLOv8n (nano) or YOLOv8s (small) for edge performance
**Framework:** Ultralytics YOLOv8
**Input:** Video frame (1280x720 or 1920x1080)
**Output:** Bounding boxes + confidence scores for "person" class only
**Optimization for edge:** Export to ONNX → TensorRT for Jetson. Target: 30 FPS on 1080p with 4 simultaneous cameras.

```python
from ultralytics import YOLO
model = YOLO('yolov8n.pt')
# Export for edge
model.export(format='engine', device=0)  # TensorRT
```

**Key parameter:** Set confidence threshold to 0.5, IOU threshold to 0.45. Below 0.5 generates too many false positives in retail (mannequins, reflections).

---

### 4.2 Single-Camera Tracking

**Model:** DeepSORT (Deep Simple Online and Realtime Tracking)
**Purpose:** Maintain consistent track IDs within a single camera's view
**Why not ByteTrack?:** DeepSORT gives better re-ID within a camera view; ByteTrack is faster but loses identity on occlusion more often. For retail with shelves causing frequent occlusion, DeepSORT is better.

**Integration:** Each camera runs its own DeepSORT instance. Output: track_id (local to camera), bounding box, frame timestamp.

**Implementation:**
```python
from deep_sort_realtime.deepsort_tracker import DeepSort
tracker = DeepSort(max_age=30, n_init=3, nn_budget=100)
tracks = tracker.update_tracks(detections, frame=frame)
```

---

### 4.3 Cloth-Changing Re-ID (Cross-Camera Identity Matching)

This is the core ML contribution. Implement CMIED-Net architecture:

**Architecture overview:**
```
Person crop (64x128 px)
        │
   ResNet-50 Backbone
        │
   Feature Disentanglement Module
   ├── Identity Branch (body shape, proportions, gait keypoints)
   │   → 256-dim identity embedding
   └── Clothing Branch (color, texture — used only during training)
        │
   Identity Embedding → Normalize → Store in gallery
```

**Training:**
- Dataset: PRCC (Person Re-ID with Cloth Change) + LaST dataset
- Loss: Triplet loss + Cross-entropy ID loss + Clothing decorrelation loss
- Optimizer: Adam, lr=0.0003, warmup 10 epochs, cosine decay
- Batch: 64 images, P=16 identities, K=4 images per identity

**Inference (cross-camera matching):**
```python
def match_across_cameras(new_embedding, gallery, threshold=0.75):
    similarities = cosine_similarity(new_embedding, gallery)
    best_match_idx = np.argmax(similarities)
    if similarities[best_match_idx] > threshold:
        return gallery_ids[best_match_idx]  # known person
    else:
        return assign_new_global_id()  # new person
```

**Gallery management:**
- Gallery = dictionary of {global_id: [list of embeddings across sightings]}
- Update gallery every time a person is seen: running average of embeddings
- Prune gallery entries not seen in 24 hours (they've left the store)

---

### 4.4 Zone Assignment

**What it is:** Map bounding box location in frame to a named store zone (e.g., "Dairy", "Snacks", "Billing Counter", "Entrance").

**Implementation:**
Define zones as polygons in image coordinates for each camera. Use point-in-polygon test to assign each tracked person to a zone.

```python
import cv2
import numpy as np

ZONES = {
    "dairy": np.array([[100, 200], [300, 200], [300, 400], [100, 400]]),
    "snacks": np.array([[350, 200], [550, 200], [550, 400], [350, 400]]),
    "billing": np.array([[600, 300], [800, 300], [800, 500], [600, 500]])
}

def get_zone(foot_point):
    for zone_name, polygon in ZONES.items():
        if cv2.pointPolygonTest(polygon, foot_point, False) >= 0:
            return zone_name
    return "aisle"
```

**Foot point:** Use bottom-center of bounding box as the person's ground position — more accurate than center for zone assignment.

---

### 4.5 Trajectory Prediction (Cloud-Side)

**Model:** Transformer-based social trajectory predictor (based on 2025 paper)

**Input format:**
```
For each customer at timestep t:
  - (x, y) position in store map coordinates
  - (x, y) of 2 nearest neighbors
  - Zone ID (one-hot encoded)
  - Time of day (normalized)
```

**Architecture:**
```python
class TrajectoryTransformer(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_layers=3):
        super().__init__()
        self.input_proj = nn.Linear(10, d_model)  # 10 input features
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.output_proj = nn.Linear(d_model, 2 * 12)  # 12 future timesteps, (x,y)
    
    def forward(self, x):  # x: (seq_len, batch, features)
        x = self.input_proj(x)
        x = self.transformer(x)
        return self.output_proj(x[-1]).reshape(-1, 12, 2)
```

**Training data:** Collect from your own system after 2-4 weeks of operation. Augment with public retail trajectory datasets (Stanford Drone Dataset adapted to indoor).

**Output use:** Aggregate predicted trajectories across all customers over 30 days → generate layout recommendation report monthly.

---

### 4.6 Person De-ReID (Privacy Unlearning Module)

**Based on:** CVPR 2025 "Person De-reidentification"

**What it does:** When admin triggers "forget customer X", modify their stored embedding so it no longer matches any future sighting.

```python
def deidentify_customer(customer_global_id, gallery, perturbation_strength=0.3):
    """
    Shifts the embedding of customer_global_id in gallery
    so future cosine similarity falls below matching threshold.
    Does not affect other customers' embeddings.
    """
    original_embedding = gallery[customer_global_id]
    # Generate orthogonal perturbation
    random_direction = np.random.randn(*original_embedding.shape)
    random_direction /= np.linalg.norm(random_direction)
    # Project out the original direction
    random_direction -= np.dot(random_direction, original_embedding) * original_embedding
    random_direction /= np.linalg.norm(random_direction)
    # Shift embedding
    new_embedding = original_embedding + perturbation_strength * random_direction
    new_embedding /= np.linalg.norm(new_embedding)
    gallery[customer_global_id] = new_embedding
    # Log the action for compliance audit trail
    log_deidentification_event(customer_global_id)
    return gallery
```

**Admin API endpoint:** `POST /api/admin/customers/{id}/forget` — triggers this function, removes name from identity graph, logs for DPDP compliance.

---

## 5. CUSTOMER IDENTITY GRAPH

This is the component that links visual identity to real identity.

### How identity is established:

```
Day 1, Customer enters → assigned Global_ID: 4821 (anonymous)
Day 1, Same customer bills → POS sends: {name: "Subhas Sharma", phone: "98XXXXXXXX", amount: 450}
System links: Global_ID 4821 ↔ Customer Record: Subhas Sharma
```

**POS Integration:** Most Indian retail POS systems (Marg ERP, Busy, Vyapar, TallyPrime) have export APIs or at minimum CSV/Excel export. Implement a lightweight POS adapter layer:

```python
class POSAdapter:
    """
    Polls POS system every 30 seconds for new transactions.
    Returns: {customer_name, phone, timestamp, items_category, amount}
    """
    def poll_transactions(self):
        # Implement per POS system
        # Priority: Vyapar API → Marg ERP API → CSV folder watch fallback
        pass
    
    def link_to_visual_identity(self, transaction, current_tracks):
        # Find the track near billing counter at transaction timestamp
        billing_zone_tracks = get_tracks_in_zone("billing", 
                                                   transaction.timestamp, 
                                                   window_seconds=30)
        if len(billing_zone_tracks) == 1:
            # High confidence — only one person at billing at that time
            link_global_id_to_customer(billing_zone_tracks[0], transaction)
```

**What is stored per customer:**

```sql
CREATE TABLE customers (
    global_id           VARCHAR(36) PRIMARY KEY,  -- UUID
    name                VARCHAR(255),              -- NULL until linked via POS
    phone_hash          VARCHAR(64),               -- SHA-256 of phone, not raw
    first_seen          TIMESTAMP,
    last_seen           TIMESTAMP,
    visit_count         INTEGER DEFAULT 0,
    avg_visit_frequency INTERVAL,                  -- e.g., "1 day" for daily
    preferred_zones     JSONB,                     -- {"dairy": 0.8, "snacks": 0.4}
    is_regular          BOOLEAN DEFAULT FALSE,     -- set if visit_count > 5 AND frequency < 3 days
    churn_alert_sent    BOOLEAN DEFAULT FALSE,
    anonymized          BOOLEAN DEFAULT FALSE      -- true after de-ReID triggered
);
```

**Regular customer detection logic:**

```python
def update_regular_status(customer):
    if customer.visit_count >= 5:
        recent_visits = get_visits(customer.global_id, last_n_days=14)
        if len(recent_visits) >= 4:  # at least 4 visits in 2 weeks
            customer.is_regular = True
            customer.avg_visit_frequency = calculate_frequency(recent_visits)
```

---

## 6. REAL-TIME WORKER ALERT SYSTEM

### Alert trigger conditions:

**Condition 1 — Regular customer enters after absence:**
```python
def check_entry_alert(global_id, current_time):
    customer = get_customer(global_id)
    if not customer.is_regular:
        return None
    
    days_absent = (current_time - customer.last_seen).days
    
    if days_absent >= 2:
        return generate_alert(customer, days_absent)

def generate_alert(customer, days_absent):
    name = customer.name if customer.name else f"Regular Customer #{customer.global_id[-4:]}"
    zones = get_top_zones(customer)  # e.g., ["dairy", "snacks"]
    
    return {
        "type": "REGULAR_CUSTOMER_RETURN",
        "message": f"{name} entering — regular customer, absent {days_absent} days. Usually visits: {', '.join(zones)}.",
        "priority": "HIGH" if days_absent > 5 else "MEDIUM",
        "customer_id": customer.global_id,
        "suggested_action": "Greet personally, ask if everything is okay."
    }
```

**Condition 2 — Regular customer browsing without purchasing (long dwell, no billing):**
```python
def check_browse_without_purchase(global_id, session_duration_minutes):
    customer = get_customer(global_id)
    if customer.is_regular and session_duration_minutes > 15:
        last_purchase_zone = get_usual_purchase_zone(global_id)
        return {
            "message": f"{customer.name or 'Regular customer'} has been browsing {session_duration_minutes} min without heading to billing. Usually buys from {last_purchase_zone}.",
            "suggested_action": "Check if they need help finding something."
        }
```

### Delivery mechanism:

Alerts delivered to workers via a **lightweight PWA (Progressive Web App)** on their phone or a small screen near the store entrance. WebSocket connection maintains real-time push.

```
Edge Server → WebSocket → Worker Device (PWA)
                        → Store Entrance Display (Raspberry Pi + monitor)
```

---

## 7. WORKER FEEDBACK / CRM NOTE SYSTEM

Workers log notes after customer interactions. 1-2 lines max, no forced form fields.

**Database:**
```sql
CREATE TABLE customer_notes (
    id              SERIAL PRIMARY KEY,
    customer_id     VARCHAR(36) REFERENCES customers(global_id),
    worker_id       INTEGER REFERENCES workers(id),
    note_text       TEXT,                          -- free text, 1-2 lines
    note_type       VARCHAR(50),                   -- 'absence_reason', 'complaint', 'positive', 'general'
    created_at      TIMESTAMP DEFAULT NOW()
);
```

**Example notes workers would log:**
- "Was out of town for 3 days, visiting relatives" (absence_reason)
- "Said eggs were not fresh last time" (complaint → store issue)
- "Asked if we stock brand X chips — we don't" (product gap insight)
- "Happy with new billing speed" (positive)

**SLM analysis of notes (weekly):**
```
SLM prompt: "Here are 47 worker notes from this week: [notes]. 
Identify: (1) recurring complaints, (2) product gaps customers asked for, 
(3) customers who mentioned competitor stores. 
Summarize in 5 bullet points for the store owner in Hindi/Hinglish."
```

---

## 8. EDGE SLM — NATURAL LANGUAGE INTERFACE

**Model:** Phi-3 Mini 4K Instruct (3.8B parameters) — runs on 8GB RAM, no GPU required
**Alternative:** Gemma 2B Instruct (lighter, slightly less capable)
**Framework:** llama.cpp for CPU inference, or Ollama for easier deployment

**System prompt for the SLM:**
```
You are RetailSense Assistant, helping a retail store owner understand their store's performance data. 
The owner may speak in Hindi, Hinglish, or English. Always respond in the same language they use.
You have access to store analytics data provided to you as JSON context.
Be concise. Give numbers when available. Suggest one actionable step per insight.
Never mention technical terms like "embeddings", "model", "algorithm".
```

**Query pipeline:**
```python
def answer_owner_query(query: str, owner_id: str) -> str:
    # 1. Fetch relevant data based on query intent
    context_data = fetch_relevant_analytics(query, owner_id)
    
    # 2. Format as structured context
    context = format_analytics_for_llm(context_data)
    
    # 3. Run SLM inference
    prompt = f"""
Store data for today:
{context}

Owner question: {query}

Answer:"""
    
    response = llm.generate(prompt, max_tokens=200, temperature=0.3)
    return response
```

**Example interactions the system must handle:**

Owner: "Aaj kitne log aaye aur kitne ne kharida?"
System fetches: today's entry count, billing zone visit count
Response: "Aaj 287 log aaye. 94 ne billing counter pe gaye — yani 33% conversion. Kal yeh 38% tha."

Owner: "Konsa section sabse zyada ignore ho raha hai is hafte?"
System fetches: zone dwell time data, avg visits per zone
Response: "Household section mein is hafte average 12 log/din gaye — store ke baaki sections ka average 67 hai. Placement ya signage check karo."

Owner: "Mere regular customers mein se kitne iss hafte nahi aaye?"
System fetches: is_regular customers, last_seen
Response: "11 regular customers 3+ din se nahi aaye. 3 ke baare mein workers ne notes likhe hain — 1 out of town tha, 2 ke liye koi reason nahi pata."

---

## 9. HEATMAP AND ANALYTICS ENGINE

### Zone Analytics (stored per 15-minute buckets):
```sql
CREATE TABLE zone_analytics (
    id              SERIAL PRIMARY KEY,
    zone_name       VARCHAR(100),
    bucket_start    TIMESTAMP,
    visitor_count   INTEGER,
    avg_dwell_secs  FLOAT,
    unique_visitors INTEGER,
    conversion_proxy FLOAT   -- % who visited zone AND went to billing
);
```

### Heatmap generation:
- Store a 2D grid (50x50) representing the store floor
- Increment cell value each time a tracked person occupies that grid cell
- Decay old values with exponential moving average (α = 0.1 daily)
- Render as heatmap overlay on store layout image for the dashboard

### Returning customer metrics:
```sql
CREATE TABLE visit_sessions (
    session_id      VARCHAR(36) PRIMARY KEY,
    customer_id     VARCHAR(36),
    entry_time      TIMESTAMP,
    exit_time       TIMESTAMP,
    zones_visited   JSONB,     -- [{"zone": "dairy", "entry": ..., "dwell_secs": 45}]
    reached_billing BOOLEAN,
    session_value   FLOAT      -- from POS if linked, else NULL
);
```

---

## 10. DATABASE ARCHITECTURE

### Edge (Local — SQLite or local Postgres):
- `tracks` — raw tracking events (ring buffer, keep last 7 days only)
- `embeddings_gallery` — visual identity gallery
- `customers` — identity graph (synced to cloud every hour)
- `customer_notes` — worker CRM notes
- `alerts_log` — which alerts were sent to which workers
- `zone_analytics` — aggregated zone data

### Cloud (AWS RDS PostgreSQL + TimescaleDB extension):
- `customers` — master identity graph
- `visit_sessions` — full journey data per visit
- `zone_analytics` — hypertable (time-series optimized)
- `worker_notes` — synced from edge
- `trajectory_training_data` — prepared data for trajectory model training
- `layout_recommendations` — monthly generated recommendations

### Why TimescaleDB:
Zone analytics and visit sessions are pure time-series data. TimescaleDB's hypertables give 10-100x query speedup on time-range queries compared to plain Postgres. Query: "average dwell time in dairy section, last 30 days, grouped by hour of day" runs in milliseconds.

---

## 11. API DESIGN (FastAPI)

### Authentication: JWT tokens, worker vs owner roles

### Core Endpoints:

**Analytics:**
```
GET  /api/analytics/summary?date=today          → daily summary stats
GET  /api/analytics/zones?from=&to=             → zone performance over time range
GET  /api/analytics/heatmap?date=               → heatmap grid data
GET  /api/analytics/conversion?from=&to=        → entry-to-purchase conversion funnel
```

**Customers:**
```
GET  /api/customers/regulars                    → list regular customers
GET  /api/customers/churned?days=3              → regulars absent for N days
GET  /api/customers/{id}/journey                → full visit history
POST /api/customers/{id}/notes                  → worker adds CRM note
POST /api/admin/customers/{id}/forget           → DPDP erasure request (triggers de-ReID)
```

**Alerts:**
```
GET  /api/alerts/active                         → current active alerts for workers
WS   /ws/alerts/{worker_id}                     → WebSocket real-time alert stream
```

**SLM Query:**
```
POST /api/query                                 → {question: "..."} → NL answer from SLM
```

**Workers:**
```
GET  /api/workers/{id}/performance              → zone coverage, alerts acknowledged
```

---

## 12. FRONTEND DASHBOARD (React)

### Owner Dashboard pages:

**1. Daily Overview**
- Today's visitor count vs yesterday vs same day last week
- Conversion rate (entries → billing)
- Churned regulars count (with names if known)
- Top insight from SLM (auto-generated daily)
- Active alerts count

**2. Store Heatmap**
- Animated heatmap over store layout image
- Time slider: see heatmap at different hours
- Zone click: shows detailed dwell time, conversion for that zone

**3. Customer Intelligence**
- Regular customers list with last seen, visit frequency, preferred zones
- Churn risk score (calculated from frequency deviation)
- Filter: at risk / active / new

**4. SLM Chat Interface**
- Simple chat box, owner types question in any language
- Response rendered below, with source data shown as expandable section

**5. Worker Notes Feed**
- Chronological feed of all worker CRM notes
- Filter by note type (complaint / absence reason / product gap)
- Weekly summary (SLM-generated) at top

### Worker App (PWA — mobile optimized):
- Alert notification with customer info
- One-tap note logging (voice-to-text for quick entry)
- Simple: no analytics, just alerts + note input

---

## 13. DEVOPS AND CLOUD SETUP

### Infrastructure as Code (Terraform):
```hcl
# Key resources to provision:
# - EC2 t3.medium for API server
# - RDS db.t3.micro PostgreSQL with TimescaleDB
# - ElastiCache Redis for session cache + alert queue
# - S3 bucket for model weights, logs
# - ECR for container registry
# - ECS Fargate for API + analytics services
```

### Docker Setup:
```dockerfile
# Edge container
FROM nvcr.io/nvidia/l4t-pytorch:r35.2.1-pth2.0-py3
COPY requirements_edge.txt .
RUN pip install -r requirements_edge.txt
COPY edge/ /app/
CMD ["python", "/app/main.py"]

# Cloud API container  
FROM python:3.11-slim
COPY requirements_api.txt .
RUN pip install -r requirements_api.txt
COPY api/ /app/
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### GitHub Actions CI/CD:
```yaml
# .github/workflows/deploy.yml
on:
  push:
    branches: [main]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - run: pip install pytest && pytest tests/
  
  deploy_api:
    needs: test
    steps:
      - name: Build and push to ECR
      - name: Update ECS service
  
  deploy_edge:
    needs: test
    steps:
      - name: Build edge Docker image
      - name: Push to edge device via SSH (or OTA update mechanism)
```

### Monitoring (Prometheus + Grafana):
Key metrics to track:
- `reid_inference_latency_ms` — P50, P95, P99
- `detection_fps_per_camera` — should stay > 20
- `cross_camera_match_accuracy` — validated against ground truth samples
- `alert_delivery_latency_ms` — time from camera to worker device
- `slm_query_latency_ms` — time for SLM to answer a query
- `active_tracks_count` — number of people currently in store
- `gallery_size` — number of unique identities in memory

---

## 14. PRIVACY AND COMPLIANCE

### DPDP Act 2023 (India) compliance checklist:
- [ ] No raw biometric data (faces) stored
- [ ] All embeddings are anonymized numerical vectors, not reversible to images
- [ ] Customer name linked only via self-provided billing data
- [ ] Right to erasure implemented (de-ReID module)
- [ ] Data retention policy: raw tracks deleted after 7 days, sessions after 1 year
- [ ] Audit log for all de-identification events
- [ ] In-store signage notice (legal requirement): "This store uses anonymous computer vision analytics for store improvement. No facial recognition is used."

### Technical privacy-by-design decisions:
- Raw video never transmitted to cloud
- Phone numbers stored as SHA-256 hash only
- Embedding vectors are not reversible to human appearance
- Per-customer data access requires admin JWT token

---

## 15. PHASED IMPLEMENTATION PLAN

### Phase 0: Setup (Week 1)
- Set up Python monorepo structure with `edge/`, `api/`, `dashboard/`, `ml/`, `infra/` directories
- Set up pre-commit hooks, black formatter, pytest structure
- Provision AWS resources via Terraform (or manually first, Terraform later)
- Set up local development with Docker Compose

### Phase 1: Detection + Single-Camera Tracking (Weeks 2-3)
- Implement YOLOv8 detection pipeline
- Integrate DeepSORT for single-camera tracking
- Test on pre-recorded retail footage (use publicly available datasets or record your own with a webcam)
- Output: stable track IDs within a single video feed with <3% ID switches

### Phase 2: Cloth-Changing Re-ID (Weeks 4-6)
- Download and prepare PRCC dataset
- Fine-tune CMIED-Net (start from pretrained ResNet-50 backbone)
- Implement gallery management system
- Implement cross-camera matching logic
- Benchmark: measure Rank-1 accuracy on PRCC test set
- Target: >70% Rank-1 accuracy (paper achieves ~85%, your fine-tuned version should get close)

### Phase 3: Zone System + Data Pipeline (Week 7)
- Implement zone polygon configuration tool (UI to draw zones on camera frame)
- Implement zone assignment logic
- Set up Kafka locally, then on AWS
- Implement edge → cloud data pipeline
- Set up TimescaleDB, create schema

### Phase 4: Customer Identity Graph + POS Integration (Week 8)
- Implement POS adapter (start with CSV polling, Vyapar API if accessible)
- Implement billing-time identity linking logic
- Implement regular customer detection
- Build customer database

### Phase 5: CRM + Alert System (Week 9)
- Implement alert trigger conditions
- Build WebSocket alert delivery
- Build worker PWA (React, mobile-optimized)
- Test end-to-end: customer enters → alert on worker phone in <3 seconds

### Phase 6: SLM Integration (Week 10)
- Deploy Phi-3 Mini via Ollama on edge device
- Write system prompt and query pipeline
- Test with 20 sample owner questions in Hindi/Hinglish/English
- Benchmark: query latency target <5 seconds on CPU

### Phase 7: Cloud Dashboard + Analytics (Weeks 11-12)
- Build React dashboard
- Implement heatmap visualization
- Implement all analytics endpoints
- Wire SLM chat interface

### Phase 8: Trajectory Prediction (Weeks 13-14)
- Collect 2 weeks of trajectory data from your own system
- Train transformer model
- Generate first layout recommendation report
- Visualize predicted flow vs actual heatmap

### Phase 9: Privacy Module + De-ReID (Week 15)
- Implement de-identification API
- Write DPDP compliance documentation
- Add audit logging

### Phase 10: DevOps + Polish (Weeks 16-17)
- Dockerize all services
- Set up GitHub Actions CI/CD
- Set up Prometheus + Grafana monitoring
- Write performance benchmarks
- Create demo video
- Write README with architecture diagram, benchmark numbers, paper references

---

## 16. KEY METRICS TO REPORT ON RESUME / IN INTERVIEWS

These are the numbers you must be able to state confidently:

- Re-ID Rank-1 accuracy: target >70% on PRCC dataset
- Worker alert latency: target <3 seconds from camera to device
- Detection throughput: X FPS across Y simultaneous cameras on edge hardware
- SLM query latency: <5 seconds on CPU
- Pipeline cost on AWS: estimate monthly cost for 10-camera store
- Re-ID improvement: cloth-changing re-ID vs standard re-ID accuracy gap (run ablation)
- De-ID effectiveness: after de-identification, future match rate should drop below 5%

---

## 17. INTERVIEW TALKING POINTS

**"What's novel about this?"**
Three 2024-2025 research papers (cloth-changing re-ID, CVPR 2025 de-reidentification, transformer trajectory prediction) implemented in a cohesive retail system. No open-source retail implementation of any of these exists.

**"Why no face recognition?"**
Deliberate privacy-by-design decision for DPDP Act 2023 compliance. Cloth-changing re-ID using body shape and gait achieves similar functionality without the legal and ethical risks.

**"Why edge-cloud split?"**
Raw video never leaves the store — privacy + bandwidth. Worker alerts need <3 second latency — cloud round-trip would be 5-10 seconds. Only derived events travel to cloud, reducing bandwidth by ~99%.

**"How does the SLM work?"**
Phi-3 Mini 3.8B runs on the edge device. It receives structured analytics data as context and answers natural language queries from the store owner. No internet required for queries. Hindi/Hinglish support out of the box.

**"How is this different from existing solutions like RetailNext?"**
RetailNext requires enterprise contracts, cloud-only, face-based, ~$2000/month. RetailSense is edge-first, privacy-compliant under Indian law, open architecture, and designed for stores that can't afford enterprise SaaS.

**"What were the hardest engineering problems?"**
(1) Cross-camera re-ID without faces — the embedding gallery needs careful management to avoid drift. (2) Linking visual identity to POS identity at the right moment — timing window had to be tuned carefully. (3) Edge performance — getting 30 FPS across 4 cameras on constrained hardware required TensorRT optimization.

---

## 18. TECH STACK SUMMARY

| Layer | Technology | Why |
|-------|-----------|-----|
| Detection | YOLOv8 (Ultralytics) | Best speed/accuracy tradeoff, easy export to TensorRT |
| Tracking | DeepSORT | Better identity maintenance under occlusion vs ByteTrack |
| Re-ID Model | CMIED-Net (PyTorch, ResNet-50 backbone) | Only cloth-changing re-ID with retail-applicable architecture |
| Trajectory | Custom Transformer (PyTorch) | Based on 2025 paper, no existing implementation |
| Edge Runtime | NVIDIA Jetson Orin / TensorRT | Edge inference with GPU acceleration |
| Edge SLM | Phi-3 Mini via Ollama | 3.8B, runs on CPU, Hindi support |
| Message Queue | Apache Kafka | Durable, handles camera event streams reliably |
| Edge DB | SQLite → local PostgreSQL | Lightweight, no cloud dependency |
| Cloud DB | PostgreSQL + TimescaleDB | Time-series queries on zone analytics |
| Cache | Redis | Alert queue, session data |
| Cloud Infra | AWS (ECS, RDS, S3, ECR) | Standard, well-documented, free tier for dev |
| IaC | Terraform | Reproducible infra |
| Backend | FastAPI (Python) | Async, fast, OpenAPI docs auto-generated |
| Frontend | React + Recharts + Leaflet | Dashboard + heatmap visualizations |
| Worker App | React PWA | Mobile-first, push notifications via WebSocket |
| CI/CD | GitHub Actions | Auto test + deploy on push |
| Monitoring | Prometheus + Grafana | Real-time pipeline health metrics |
| Containerization | Docker + Docker Compose | Reproducible dev + prod environments |

---

## 19. REPOSITORY STRUCTURE

```
retailsense/
├── edge/
│   ├── detection/          # YOLOv8 inference wrapper
│   ├── tracking/           # DeepSORT integration
│   ├── reid/               # CMIED-Net model + gallery management
│   │   ├── model.py        # Architecture
│   │   ├── train.py        # Fine-tuning on PRCC
│   │   ├── gallery.py      # Embedding gallery CRUD
│   │   └── deidentify.py   # De-ReID module
│   ├── zones/              # Zone assignment + polygon config
│   ├── pipeline.py         # Main edge loop orchestrator
│   ├── slm/                # Phi-3 Mini wrapper
│   │   ├── client.py       # Ollama API client
│   │   └── prompts.py      # System prompts + query templates
│   ├── pos_adapter/        # POS integration
│   │   ├── base.py         # Abstract adapter
│   │   ├── vyapar.py       # Vyapar-specific
│   │   └── csv_watcher.py  # CSV folder polling fallback
│   └── alerts/             # Alert generation + WebSocket push
│
├── api/
│   ├── routers/            # FastAPI route handlers
│   ├── models/             # SQLAlchemy models
│   ├── services/           # Business logic
│   └── main.py
│
├── dashboard/              # React frontend
│   ├── src/
│   │   ├── pages/
│   │   ├── components/
│   │   └── hooks/
│
├── worker_app/             # React PWA for workers
│
├── ml/
│   ├── reid/               # Training scripts
│   ├── trajectory/         # Transformer model training
│   └── datasets/           # Dataset download + prep scripts
│
├── infra/
│   ├── terraform/          # AWS infrastructure
│   ├── docker/             # Dockerfiles
│   └── monitoring/         # Prometheus + Grafana configs
│
├── tests/
│   ├── unit/
│   └── integration/
│
├── .github/workflows/      # CI/CD
├── docker-compose.yml      # Local development
└── README.md               # Architecture diagram, benchmarks, paper refs
```

---

## 20. DATASETS NEEDED

| Dataset | Purpose | Download |
|---------|---------|----------|
| PRCC | Cloth-changing re-ID training | https://drive.google.com/file/d/1yTYawRm4ap3M-j0PjLQJ--xmZHseFDLz |
| Market-1501 | Standard re-ID pre-training | http://www.liangzheng.org/Project/project_reid.html |
| LaST | Large-scale long-term re-ID | https://github.com/shuxjweb/last |
| Stanford Drone | Trajectory prediction (adapt to indoor) | https://cvgl.stanford.edu/projects/uav_data/ |

For retail-specific data: record your own test footage with a webcam in a mock "store" setup with shelves. 30 minutes of footage with 10-15 people moving through is enough to validate the pipeline end-to-end.

---

*This document covers the full scope of RetailSense as discussed. Every section maps to a real implementation task. Start with Phase 1 and work sequentially — the ML pipeline is the critical path, everything else depends on having reliable track IDs.*
