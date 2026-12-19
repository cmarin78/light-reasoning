"""Vision sensory engine for Synap (Face Detection via SCRFD, Recognition via ArcFace).

Operates strictly on CPU pool using AVX-512, preserving 100% of GPU VRAM for the 14B Master LLM.
Features:
- Sub-40ms Face Detection with 5-point facial landmark alignment (SCRFD ONNX)
- 512-dimensional metric face embeddings (ArcFace R100 ONNX)
- HNSW Vector indexing via USearch (Cosine metric)
- Persistent Graph Identity anchoring via KùzuDB UserIdentity nodes
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Final

import numpy as np

logger = logging.getLogger("synap.sensory.vision")

DEFAULT_SCRFD_MODEL: Final[str] = "./data/models/vision/scrfd_2.5g.onnx"
DEFAULT_ARCFACE_MODEL: Final[str] = "./data/models/vision/arcface_r100.onnx"
DEFAULT_FACES_INDEX: Final[str] = "./data/faces.usearch"
DEFAULT_FACES_KEYS: Final[str] = "./data/faces.keys.json"

# Canonical ArcFace 5-point landmark coordinates on 112x112 aligned crop
ARCFACE_REF_LANDMARKS: Final[np.ndarray] = np.array(
    [
        [38.2946, 51.6963],  # left eye
        [73.5318, 51.5014],  # right eye
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # left mouth corner
        [70.7299, 92.2041],  # right mouth corner
    ],
    dtype=np.float32,
)


class VisionEngine:
    """Manages visual facial perception, alignment, embedding extraction, and identity matching."""

    def __init__(
        self,
        scrfd_model_path: str = DEFAULT_SCRFD_MODEL,
        arcface_model_path: str = DEFAULT_ARCFACE_MODEL,
        faces_index_path: str = DEFAULT_FACES_INDEX,
        faces_keys_path: str = DEFAULT_FACES_KEYS,
        kuzu_engine: Any | None = None,
        cpu_threads: int = 4,
    ) -> None:
        self.scrfd_model_path = Path(scrfd_model_path).resolve()
        self.arcface_model_path = Path(arcface_model_path).resolve()
        self.faces_index_path = Path(faces_index_path).resolve()
        self.faces_keys_path = Path(faces_keys_path).resolve()
        self.kuzu_engine = kuzu_engine
        self.cpu_threads = cpu_threads

        self._det_session: Any | None = None
        self._rec_session: Any | None = None
        self._usearch_index: Any | None = None
        self._keys_map: dict[str, Any] = {}
        self._next_key: int = 1

        self._load_keys_map()

    def _load_keys_map(self) -> None:
        """Load persistent key mapping from disk."""
        if self.faces_keys_path.exists():
            try:
                with open(self.faces_keys_path, "r", encoding="utf-8") as f:
                    self._keys_map = json.load(f)
                if self._keys_map:
                    max_key = max(int(k) for k in self._keys_map.keys())
                    self._next_key = max_key + 1
            except Exception as exc:
                logger.warning("failed to load faces keys map: %s", exc)
                self._keys_map = {}

    def _save_keys_map(self) -> None:
        """Persist key mapping to disk."""
        self.faces_keys_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(self.faces_keys_path, "w", encoding="utf-8") as f:
                json.dump(self._keys_map, f, indent=2, ensure_ascii=False)
        except Exception as exc:
            logger.error("failed to save faces keys map: %s", exc)

    def _ensure_usearch(self) -> Any:
        """Initialize or load USearch 512-d index."""
        if self._usearch_index is None:
            try:
                from usearch.index import Index  # type: ignore[import-untyped]
                self._usearch_index = Index(ndim=512, metric="cos", dtype="f32")
                if self.faces_index_path.exists():
                    self._usearch_index.load(str(self.faces_index_path))
                    logger.info("loaded USearch face index from %s", self.faces_index_path)
            except Exception as exc:
                logger.error("failed to initialize USearch index: %s", exc)
                raise
        return self._usearch_index

    def _ensure_models(self) -> tuple[Any, Any]:
        """Lazy load ONNX Runtime sessions on CPU."""
        import onnxruntime as ort  # type: ignore[import-untyped]

        if self._det_session is None:
            if not self.scrfd_model_path.exists():
                raise FileNotFoundError(f"SCRFD model missing at {self.scrfd_model_path}")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.cpu_threads
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._det_session = ort.InferenceSession(
                str(self.scrfd_model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )

        if self._rec_session is None:
            if not self.arcface_model_path.exists():
                raise FileNotFoundError(f"ArcFace model missing at {self.arcface_model_path}")
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.cpu_threads
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._rec_session = ort.InferenceSession(
                str(self.arcface_model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )

        return self._det_session, self._rec_session

    @staticmethod
    def _read_image(image_input: str | bytes | np.ndarray) -> np.ndarray:
        """Decode input image into BGR numpy array."""
        import cv2  # type: ignore[import-untyped]

        if isinstance(image_input, np.ndarray):
            return image_input

        if isinstance(image_input, str):
            if image_input.startswith("data:image"):
                # Data URL
                _, b64data = image_input.split(",", 1)
                image_bytes = base64.b64decode(b64data)
            elif os.path.exists(image_input):
                img = cv2.imread(image_input)
                if img is None:
                    raise ValueError(f"Failed to load image from path: {image_input}")
                return img
            else:
                # Direct base64 string
                image_bytes = base64.b64decode(image_input)
        elif isinstance(image_input, bytes):
            image_bytes = image_input
        else:
            raise TypeError(f"Unsupported image type: {type(image_input)}")

        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Failed to decode image from buffer")
        return img

    @staticmethod
    def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.4) -> list[int]:
        """Fast Vectorized Non-Maximum Suppression."""
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]

        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep: list[int] = []
        while order.size > 0:
            i = order[0]
            keep.append(int(i))
            if order.size == 1:
                break
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

            inds = np.where(iou <= iou_thresh)[0]
            order = order[inds + 1]

        return keep

    def detect_faces(
        self,
        image_input: str | bytes | np.ndarray,
        conf_threshold: float = 0.5,
        nms_threshold: float = 0.4,
    ) -> list[dict[str, Any]]:
        """Detect faces in an image using SCRFD on CPU."""
        import cv2  # type: ignore[import-untyped]

        img = self._read_image(image_input)
        orig_h, orig_w = img.shape[:2]

        det_session, _ = self._ensure_models()

        # Letterbox / resize to 640x640 keeping aspect ratio
        scale = min(640 / orig_w, 640 / orig_h)
        nw, nh = int(orig_w * scale), int(orig_h * scale)
        resized = cv2.resize(img, (nw, nh))
        padded = np.zeros((640, 640, 3), dtype=np.uint8)
        padded[:nh, :nw] = resized

        # Preprocess to NCHW float32 normalized [-1, 1]
        blob = (padded.astype(np.float32) - 127.5) / 128.0
        blob = blob.transpose(2, 0, 1)[np.newaxis, ...]

        # Run ONNX inference
        outs = det_session.run(None, {"input.1": blob})

        scores_list = outs[0:3]
        bboxes_list = outs[3:6]
        kps_list = outs[6:9]

        strides = [8, 16, 32]
        all_boxes = []
        all_scores = []
        all_kps = []

        for stride, s_out, b_out, k_out in zip(strides, scores_list, bboxes_list, kps_list):
            feat_h, feat_w = 640 // stride, 640 // stride
            xv, yv = np.meshgrid(np.arange(feat_w), np.arange(feat_h))
            anchors = np.stack([xv.flatten() * stride, yv.flatten() * stride], axis=-1)
            anchors = np.repeat(anchors, 2, axis=0)

            scores = s_out[0].flatten()
            bboxes = b_out[0] * stride
            kps = k_out[0] * stride

            pos_idx = np.where(scores > conf_threshold)[0]
            for idx in pos_idx:
                score = scores[idx]
                ax, ay = anchors[idx]
                dx1, dy1, dx2, dy2 = bboxes[idx]
                x1 = (ax - dx1) / scale
                y1 = (ay - dy1) / scale
                x2 = (ax + dx2) / scale
                y2 = (ay + dy2) / scale

                # Clip to original image bounds
                x1 = max(0.0, min(float(x1), float(orig_w)))
                y1 = max(0.0, min(float(y1), float(orig_h)))
                x2 = max(0.0, min(float(x2), float(orig_w)))
                y2 = max(0.0, min(float(y2), float(orig_h)))

                pts = []
                for p in range(5):
                    px = (ax + kps[idx, p * 2]) / scale
                    py = (ay + kps[idx, p * 2 + 1]) / scale
                    pts.append([float(px), float(py)])

                all_boxes.append([x1, y1, x2, y2])
                all_scores.append(float(score))
                all_kps.append(pts)

        if not all_boxes:
            return []

        boxes_arr = np.array(all_boxes, dtype=np.float32)
        scores_arr = np.array(all_scores, dtype=np.float32)
        keep = self._nms(boxes_arr, scores_arr, iou_thresh=nms_threshold)

        results = []
        for idx in keep:
            results.append(
                {
                    "score": round(float(scores_arr[idx]), 4),
                    "bbox": [round(float(c), 1) for c in boxes_arr[idx]],
                    "landmarks": all_kps[idx],
                }
            )
        return results

    def align_and_crop(
        self,
        image_input: str | bytes | np.ndarray,
        landmarks: list[list[float]] | np.ndarray | None = None,
        bbox: list[float] | None = None,
    ) -> np.ndarray:
        """Align and crop face to 112x112 using 5 facial landmarks or bounding box fallback."""
        import cv2  # type: ignore[import-untyped]

        img = self._read_image(image_input)

        if landmarks is not None and len(landmarks) == 5:
            src_pts = np.array(landmarks, dtype=np.float32)
            M, _ = cv2.estimateAffinePartial2D(src_pts, ARCFACE_REF_LANDMARKS)
            if M is not None:
                warped = cv2.warpAffine(img, M, (112, 112), borderValue=0.0)
                return warped

        # Fallback to bounding box crop
        if bbox is not None and len(bbox) == 4:
            x1, y1, x2, y2 = [int(round(c)) for c in bbox]
            h, w = img.shape[:2]
            # Add 10% margin
            bw, bh = x2 - x1, y2 - y1
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            side = max(bw, bh) * 1.1
            nx1 = max(0, int(cx - side / 2))
            ny1 = max(0, int(cy - side / 2))
            nx2 = min(w, int(cx + side / 2))
            ny2 = min(h, int(cy + side / 2))
            crop = img[ny1:ny2, nx1:nx2]
            if crop.size > 0:
                return cv2.resize(crop, (112, 112))

        # Extreme fallback: resize entire frame to 112x112
        return cv2.resize(img, (112, 112))

    def extract_embedding(self, face_crop_112: np.ndarray) -> np.ndarray:
        """Extract 512-dimensional L2-normalized ArcFace embedding on CPU."""
        _, rec_session = self._ensure_models()

        if face_crop_112.shape[:2] != (112, 112):
            import cv2  # type: ignore[import-untyped]
            face_crop_112 = cv2.resize(face_crop_112, (112, 112))

        # ArcFace input shape: [1, 112, 112, 3] float32 normalized [-1, 1]
        face_blob = (face_crop_112.astype(np.float32) - 127.5) / 128.0
        face_blob = np.expand_dims(face_blob, axis=0)

        outs = rec_session.run(None, {"input_1": face_blob})
        emb = outs[0][0].astype(np.float32)
        norm = np.linalg.norm(emb)
        if norm > 1e-6:
            emb = emb / norm
        return emb

    def register_user(
        self,
        name: str,
        image_input: str | bytes | np.ndarray | None = None,
        embedding: np.ndarray | list[float] | None = None,
        user_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Register a user face embedding in USearch and persist identity in KùzuDB."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("name is required for registration")

        clean_id = (
            user_id.strip()
            if user_id
            else f"user_{clean_name.lower().replace(' ', '_')}_{int(time.time()) % 10000}"
        )

        emb_vector: np.ndarray
        detected_bbox: list[float] | None = None

        if embedding is not None:
            emb_vector = np.array(embedding, dtype=np.float32)
            if emb_vector.shape != (512,):
                raise ValueError(f"Expected 512-d embedding, got shape {emb_vector.shape}")
            norm = np.linalg.norm(emb_vector)
            if norm > 1e-6:
                emb_vector = emb_vector / norm
        elif image_input is not None:
            faces = self.detect_faces(image_input)
            if not faces:
                raise ValueError("No face detected in the provided image")
            # Select most prominent face
            best_face = max(faces, key=lambda f: f["score"])
            detected_bbox = best_face["bbox"]
            aligned = self.align_and_crop(image_input, landmarks=best_face["landmarks"])
            emb_vector = self.extract_embedding(aligned)
        else:
            raise ValueError("Either image_input or embedding must be provided")

        usearch_index = self._ensure_usearch()

        key = self._next_key
        self._next_key += 1

        usearch_index.add(key, emb_vector)
        self.faces_index_path.parent.mkdir(parents=True, exist_ok=True)
        usearch_index.save(str(self.faces_index_path))

        now_ms = int(time.time() * 1000)
        self._keys_map[str(key)] = {
            "key": key,
            "user_id": clean_id,
            "name": clean_name,
            "created_at": now_ms,
            "last_seen": now_ms,
            "metadata": metadata or {},
        }
        self._save_keys_map()

        # Update KùzuDB UserIdentity node if available
        if self.kuzu_engine is not None:
            try:
                self.kuzu_engine.upsert_user_identity(
                    user_id=clean_id,
                    name=clean_name,
                    metadata=metadata or {},
                    timestamp=now_ms,
                )
            except Exception as exc:
                logger.warning("failed to sync user identity with KuzuDB: %s", exc)

        return {
            "status": "ok",
            "key": key,
            "user_id": clean_id,
            "name": clean_name,
            "bbox": detected_bbox,
            "embedding_dim": 512,
        }

    def identify_faces(
        self,
        image_input: str | bytes | np.ndarray,
        threshold: float = 0.40,
    ) -> list[dict[str, Any]]:
        """Detect all faces in frame, extract embeddings, and identify users via USearch."""
        faces = self.detect_faces(image_input)
        if not faces:
            return []

        usearch_index = self._ensure_usearch()
        has_vectors = len(self._keys_map) > 0 and len(usearch_index) > 0

        now_ms = int(time.time() * 1000)
        results = []

        for face in faces:
            aligned = self.align_and_crop(image_input, landmarks=face["landmarks"], bbox=face["bbox"])
            emb = self.extract_embedding(aligned)

            identified = False
            user_id: str | None = None
            user_name: str | None = None
            min_dist = 1.0

            if has_vectors:
                try:
                    matches = usearch_index.search(emb, count=1)
                    if len(matches.keys) > 0:
                        matched_key = int(matches.keys[0])
                        dist = float(matches.distances[0])
                        min_dist = dist
                        if dist < threshold:
                            user_meta = self._keys_map.get(str(matched_key))
                            if user_meta:
                                identified = True
                                user_id = user_meta["user_id"]
                                user_name = user_meta["name"]
                                user_meta["last_seen"] = now_ms
                                self._save_keys_map()

                                if self.kuzu_engine is not None:
                                    try:
                                        self.kuzu_engine.upsert_user_identity(
                                            user_id=user_id,
                                            name=user_name,
                                            timestamp=now_ms,
                                        )
                                        self.kuzu_engine.record_user_recognition(
                                            user_id=user_id,
                                            universe_id="univ-default",
                                            timestamp=now_ms,
                                        )
                                    except Exception as exc:
                                        logger.debug("kuzu sync failed: %s", exc)
                except Exception as exc:
                    logger.error("usearch search failed: %s", exc)

            confidence = max(0.0, min(1.0, 1.0 - min_dist)) if identified else 0.0

            results.append(
                {
                    "identified": identified,
                    "user_id": user_id,
                    "name": user_name,
                    "confidence": round(confidence, 4),
                    "distance": round(min_dist, 4),
                    "bbox": face["bbox"],
                    "landmarks": face["landmarks"],
                    "score": face["score"],
                }
            )

        return results

    def list_users(self) -> list[dict[str, Any]]:
        """List all users registered in the vision index."""
        users_by_id: dict[str, dict[str, Any]] = {}
        for entry in self._keys_map.values():
            uid = entry["user_id"]
            if uid not in users_by_id or entry["last_seen"] > users_by_id[uid]["last_seen"]:
                users_by_id[uid] = entry
        return sorted(users_by_id.values(), key=lambda u: u.get("last_seen", 0), reverse=True)

    def analyze_scene(self, image_input: str | bytes | np.ndarray) -> dict[str, Any]:
        """Perform multimodal scene perception: faces, OCR text/diagrams, and lighting."""
        import tempfile
        import cv2  # type: ignore[import-untyped]
        from mcp.tools.ocr import ocr

        img = self._read_image(image_input)
        h, w = img.shape[:2]

        # 1. Luminance & Lighting
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        lighting_desc = (
            "óptima"
            if 90 <= brightness <= 200
            else ("tenue/oscura" if brightness < 90 else "sobreexpuesta")
        )

        # 2. Facial perception
        faces = self.identify_faces(img)
        recognized_names = [f["name"] for f in faces if f.get("identified") and f.get("name")]
        unknown_faces = len(faces) - len(recognized_names)

        # 3. OCR Text & Diagram extraction
        ocr_text = ""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            cv2.imwrite(tf.name, img)
            temp_path = tf.name
        try:
            ocr_res = ocr(temp_path, language="eng+spa")
            if ocr_res.get("status") == "success":
                ocr_text = ocr_res.get("text", "").strip()
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

        # 4. Synthesize scene summary
        parts: list[str] = []
        if recognized_names:
            parts.append(f"Persona identificada en cámara: {', '.join(recognized_names)}")
        elif unknown_faces > 0:
            parts.append(f"{unknown_faces} rostro(s) detectado(s) sin registrar")
        else:
            parts.append("No se detectaron rostros en la escena")

        parts.append(f"Iluminación {lighting_desc} (brillo medio: {brightness:.1f}/255)")

        if ocr_text:
            parts.append(f"Texto/diagrama detectado: '{ocr_text}'")

        description = " · ".join(parts)

        return {
            "status": "ok",
            "resolution": [w, h],
            "brightness": round(brightness, 1),
            "lighting": lighting_desc,
            "faces_count": len(faces),
            "faces": faces,
            "recognized_users": recognized_names,
            "ocr_text": ocr_text,
            "has_text": bool(ocr_text),
            "description": description,
        }


_GLOBAL_VISION_ENGINE: VisionEngine | None = None


def get_vision_engine(kuzu_engine: Any | None = None) -> VisionEngine:
    """Singleton getter for the Vision sensory engine."""
    global _GLOBAL_VISION_ENGINE
    if _GLOBAL_VISION_ENGINE is None:
        _GLOBAL_VISION_ENGINE = VisionEngine(kuzu_engine=kuzu_engine)
    elif kuzu_engine is not None and _GLOBAL_VISION_ENGINE.kuzu_engine is None:
        _GLOBAL_VISION_ENGINE.kuzu_engine = kuzu_engine
    return _GLOBAL_VISION_ENGINE
