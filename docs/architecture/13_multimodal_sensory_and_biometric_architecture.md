# Multimodal Sensory & Biometric Identity Architecture

Status: **Specification & Design Blueprint** — preparatory ground for future audition (STT/TTS), visual perception, facial recognition, and continuous biometric personalization.

---

## 1. System Overview & Architectural Motivation

Synap's cognitive loop is founded on text and graph representations. Adding audio and visual capabilities directly into the core 14B LLM (e.g. naive multimodal token interleaving) would catastrophically compromise the operational envelope:
1. **VRAM Exhaustion:** Large vision-language models (VLMs) and unquantized audio encoders require 4–8 GB of dedicated VRAM, exceeding the 14.8 GB ceiling on the RTX 4060 Ti.
2. **KV Cache Prefix Invalidation:** Interleaving dynamic image and audio tokens into the prefix destroys the static Zone 1 KV cache, blowing TTFT from $<800$ ms up to $>4,000$ ms.
3. **GPU Compute Contention:** Running continuous STT and visual frame feature extraction on GPU creates scheduling contention with autoregressive LLM decoding.

To resolve these constraints, Synap adopts an **Asymmetric Peripheral Perception Architecture**:

```mermaid
flowchart TD
    subgraph Sensory_Peripherals ["CPU Sensory Peripherals (Ryzen 9950X / AVX-512)"]
        MIC["Audio Input (Microphone)"] --> STT["Whisper / Moonshine ONNX<br/>Streaming STT"]
        CAM["Video / Camera Feed"] --> FACE["InsightFace / MobileFaceNet<br/>Biometric Embedding"]
        CAM --> VLM["Quantized Vision Encoder<br/>Visual Concept Extractor"]
        TTS["Kokoro / Piper ONNX<br/>Streaming Neural TTS"] --> SPK["Audio Output (Speakers)"]
    end

    subgraph Memory_Layer ["Persistent Graph Substrate (KùzuDB & DuckDB)"]
        USER_NODE[("User Entity Node<br/>(u:User {name, biometric_id})")]
        GRAPH[("Reasoning Graph<br/>(Concepts & Recipes)")]
        WAL[("Episodic WAL<br/>(DuckDB)")]
    end

    subgraph Cognitive_Core ["Inference Core (RTX 4060 Ti - 16 GB)"]
        ZONE1["Zone 1: Static Prefix (2k Tokens)<br/>100% Invariant KV Cache"]
        ZONE2["Zone 2: Subgraph & Biometric Context<br/>[USER: &lt;name&gt;] + Heuristics"]
        ZONE3["Zone 3: Rolling Buffer (17,664 Tokens)<br/>Chronological Transcripts"]
        LLM["Qwen 2.5 14B Q4_K_M<br/>Autoregressive Engine"]
    end

    STT -->|Transcribed Text| ZONE3
    STT -->|Transcribed Turn| WAL
    FACE -->|Matched Identity| USER_NODE
    USER_NODE -->|Declarative Tag| ZONE2
    VLM -->|Extracted Concept Nodes| GRAPH
    ZONE2 --> LLM
    ZONE1 --> LLM
    ZONE3 --> LLM
    LLM -->|Text Stream Tokens| TTS
```

---

## 2. Sensory Subsystem Specifications

### 2.1 Audition: Low-Latency Streaming STT (Speech-to-Text)
- **Engine:** Whisper.cpp / Moonshine ONNX executed strictly on the CPU execution provider via `onnxruntime` with AVX-512 acceleration.
- **Hardware Footprint:**
  - VRAM: **0 MB** (strictly preserved for the 14B model).
  - CPU: 4 dedicated threads on the Ryzen 9950X.
  - Streaming latency: $< 180$ ms per audio chunk (chunk length: 500 ms with sliding context).
- **Integration Path:**
  - Audio frames are streamed over WebSocket (`/v1/audio/stream`).
  - Emitted text is forwarded to the active universe as an incoming user turn, logged immediately into the DuckDB WAL.

### 2.2 Voice: Streaming Neural Text-to-Speech (TTS)
- **Engine:** Piper / Kokoro ONNX high-quality multi-speaker neural synthesizer.
- **Hardware Footprint:**
  - VRAM: **0 MB**.
  - Real-time factor (RTF): $< 0.15$ on 4 CPU threads (generates 10 seconds of natural speech in $< 1.5$ seconds).
- **Streaming Handshake:**
  - As the 14B model emits completion tokens over SSE, sentence-boundary detectors (`.`, `?`, `!`, `\n`) chunk the text stream.
  - Chunks are synthesized concurrently on CPU and streamed to the client as Opus/PCM audio buffers.

### 2.3 Vision: Facial Recognition & Biometric Identity Grounding
- **Engine:** InsightFace / MobileFaceNet (ONNX CPU backend).
- **Operational Model:**
  1. The peripheral camera captures faces at 1–2 Hz (no GPU load).
  2. An embedding vector $v_{\text{face}} \in \mathbb{R}^{512}$ is generated.
  3. Cosine similarity is computed against registered user embeddings stored in KùzuDB:
     $$\text{sim}(v_{\text{face}}, v_{\text{stored}}) = \frac{v_{\text{face}} \cdot v_{\text{stored}}}{\|v_{\text{face}}\| \|v_{\text{stored}}\|}$$
  4. If $\text{sim} \ge 0.78$, the active session identity is anchored to the identified `User` node (e.g. `User(id='user_cesar')`).
- **Graph Schema Extensions:**
  ```cypher
  CREATE NODE TABLE User (
      id STRING,
      name STRING,
      face_embedding FLOAT[512],
      voice_embedding FLOAT[256],
      created_at INT64,
      last_seen INT64,
      PRIMARY KEY (id)
  );

  CREATE REL TABLE INTERACTED_WITH (
      FROM EpisodicEvent TO User,
      timestamp INT64
  );

  CREATE REL TABLE PREFERS (
      FROM User TO Recipe,
      weight DOUBLE,
      PRIMARY KEY (weight)
  );
  ```

### 2.4 Continuous Dialogue Learning & Personalization
- Every interaction turn is tagged with `user_id`.
- Successful solutions and preferred recipes reinforce the edge `(u:User)-[r:PREFERS]->(rec:Recipe)` via standard Hebbian updating:
  $$W_{ur}(t) = W_{ur}(0) \cdot e^{-\lambda \Delta t} + \alpha \cdot \ln(1 + \text{co-occurrences}_{ur})$$
- When the user is recognized, their top preferred heuristics and personal idioms are pre-loaded into the Zone 2 context budget ($< 400$ tokens), creating instant personal recall without fine-tuning weights.

---

## 3. Hardware Budget & Verification Gates

| Subsystem | Execution Unit | Memory Ceiling | Latency SLA | Target Model |
| :--- | :--- | :--- | :--- | :--- |
| **STT Engine** | CPU (4 Threads, AVX-512) | $\le 1.2$ GB DDR5 (0 MB VRAM) | $< 250$ ms | Moonshine / Whisper Small ONNX |
| **TTS Engine** | CPU (4 Threads, AVX-512) | $\le 800$ MB DDR5 (0 MB VRAM) | RTF $< 0.20$ | Kokoro / Piper ONNX |
| **Face Biometrics** | CPU (2 Threads, ONNX) | $\le 400$ MB DDR5 (0 MB VRAM) | $< 45$ ms / frame | MobileFaceNet / ArcFace ONNX |
| **Core 14B Inference** | GPU (RTX 4060 Ti 16 GB) | $\le 14.8$ GB VRAM | $> 35$ tok/s | Qwen 2.5 14B Q4_K_M |

---

## 4. Next Implementation Steps (When Activated)

1. **Schema Migration:** Add `User` node and `PREFERS` / `INTERACTED_WITH` relationship tables in `src/storage/kuzu_graph.py`.
2. **Audio Worker Daemon:** Build `src/sensors/audio_worker.py` integrating the lightweight ONNX STT/TTS pipelines.
3. **Biometric Grounding Middleware:** Add facial recognition event dispatcher in `src/gateway/server.py` injecting `user_id` into the session context.
4. **End-to-End Test Suite:** Create `tests/test_multimodal_biometrics.py` validating zero-VRAM overhead and Zone 1 cache invariance.
