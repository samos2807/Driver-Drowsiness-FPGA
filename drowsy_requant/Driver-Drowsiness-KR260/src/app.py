#!/usr/bin/env python3
"""
Ultimate Drowsiness Detection System - FINAL VERSION
Features:
- Higher resolution (640x480)
- Alert below face (not covering it)
- Reason displayed in info panel
- Print every frame for real-time feedback
- Clean minimalist design
"""

import time
import numpy as np
import cv2
import xir
import vart
from collections import deque
import os
import dlib
from scipy.spatial import distance as dist

# ============================================================
# Configuration
# ============================================================
XMODEL_PATH = "/home/petalinux/drowsy_detection/mobilenet_final.xmodel"
PREDICTOR_PATH = "/home/petalinux/drowsy_detection/shape_predictor_68_face_landmarks.dat"
CAM_INDEX = 0
RUN_SECONDS = 60
OUTPUT_VIDEO = f"/home/petalinux/drowsy_{int(time.time())}.avi"

WINDOW_SIZE = 10
DROWSY_ENTER_THRESHOLD = 40
DROWSY_EXIT_THRESHOLD = 30

# EAR parameters
EYE_AR_THRESH = 0.25
EYE_AR_CONSEC_FRAMES = 3

# UI Colors - Professional palette
COLOR_AWAKE = (147, 112, 219)      # Purple (elegant)
COLOR_DROWSY = (100, 100, 255)     # Light red (warning but not aggressive)
COLOR_ALERT = (0, 0, 255)          # Bright red (danger)
COLOR_TEXT = (255, 255, 255)       # White
COLOR_PANEL_BG = (40, 40, 40)      # Dark gray
COLOR_EYE_POINTS = (100, 200, 255) # Yellow-ish (subtle)

# ============================================================
# Model Loading Helpers
# ============================================================

def get_children_safe(subg):
    if hasattr(subg, "children"):
        return list(subg.children)
    if hasattr(subg, "get_children"):
        return list(subg.get_children())
    return []

def get_dpu_subgraph(graph):
    root = graph.get_root_subgraph()
    children = get_children_safe(root)
    q = children[:]
    all_sgs = []
    while q:
        sg = q.pop(0)
        all_sgs.append(sg)
        q.extend(get_children_safe(sg))
    
    dpu_sgs = [sg for sg in all_sgs
              if sg.has_attr("device") and str(sg.get_attr("device")).upper() == "DPU"]
    
    if not dpu_sgs:
        raise RuntimeError("No DPU subgraph found!")
    return dpu_sgs[0]

def tensor_dtype_to_numpy(tensor):
    dt = str(tensor.dtype).upper()
    if "INT8" in dt:
        return np.int8
    if "UINT8" in dt:
        return np.uint8
    if "FLOAT" in dt:
        return np.float32
    return np.uint8

# ============================================================
# Preprocessing
# ============================================================

def preprocess_face(face_bgr, target_shape, np_dtype):
    H, W = target_shape[1], target_shape[2]
    
    img = cv2.resize(face_bgr, (W, H))
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_float = img_rgb.astype(np.float32) / 255.0
    
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_normalized = (img_float - mean) / std
    
    if np_dtype == np.int8:
        inp = np.clip(img_normalized * 64.0, -128, 127).astype(np.int8)
    else:
        inp = img_normalized.astype(np_dtype)
    
    return np.expand_dims(inp, axis=0)

# ============================================================
# Eye Aspect Ratio (EAR) Calculation
# ============================================================

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

def get_eye_landmarks(shape, eye_indices):
    eye = []
    for i in eye_indices:
        eye.append((shape.part(i).x, shape.part(i).y))
    return np.array(eye)

# ============================================================
# Professional UI Drawing
# ============================================================

def draw_info_panel(frame, state, drowsy_ratio, ear, fps, reason):
    """
    Draw professional info panel on the side with reason
    """
    h, w = frame.shape[:2]
    
    # Semi-transparent panel on top-left
    panel_width = 150
    panel_height = 110
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_width, panel_height), COLOR_PANEL_BG, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # Status color
    status_color = COLOR_DROWSY if state == 'Drowsy' else COLOR_AWAKE
    
    # Draw info - clean and minimal
    y_offset = 20
    cv2.putText(frame, state, (8, y_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2, cv2.LINE_AA)
    
    y_offset += 22
    cv2.putText(frame, f"Score: {drowsy_ratio*100:.0f}%", (8, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT, 1, cv2.LINE_AA)
    
    y_offset += 20
    cv2.putText(frame, f"EAR: {ear:.2f}", (8, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT, 1, cv2.LINE_AA)
    
    y_offset += 20
    cv2.putText(frame, f"FPS: {fps:.1f}", (8, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_TEXT, 1, cv2.LINE_AA)
    
    # Reason in panel
    if reason not in ['STARTING', 'NO_FACE', 'COMBINED']:
        y_offset += 22
        reason_map = {
            'EYES_CLOSED': 'Eyes Closed',
            'YAWN': 'Yawning',
            'HEAD_DROP': 'Head Drop'
        }
        reason_text = reason_map.get(reason, reason)
        cv2.putText(frame, reason_text, (8, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_ALERT, 1, cv2.LINE_AA)

def draw_thin_bbox(frame, x, y, w, h, color, thickness=1):
    """
    Draw thin professional bounding box
    """
    cv2.rectangle(frame, (x, y), (x+w, y+h), color, thickness, cv2.LINE_AA)

def draw_alert_below_face(frame, x, y, w, h, reason):
    """
    Draw alert BELOW the face bounding box
    """
    reason_map = {
        'HEAD_DROP': "HEAD DROP!",
        'EYES_CLOSED': "EYES CLOSED!",
        'YAWN': "YAWNING!",
        'COMBINED': "DROWSY!"
    }
    text = reason_map.get(reason, "DROWSY!")
    
    font_scale = 0.7
    thickness = 2
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    
    alert_x = x + (w - text_w) // 2
    alert_y = y + h + 35
    
    padding = 8
    cv2.rectangle(frame, 
                  (alert_x - padding, alert_y - text_h - padding),
                  (alert_x + text_w + padding, alert_y + padding),
                  COLOR_PANEL_BG, -1)
    
    cv2.rectangle(frame,
                  (alert_x - padding, alert_y - text_h - padding),
                  (alert_x + text_w + padding, alert_y + padding),
                  COLOR_ALERT, 2)
    
    cv2.putText(frame, text, (alert_x, alert_y), 
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, COLOR_ALERT, thickness, cv2.LINE_AA)

# ============================================================
# Drowsiness Detector
# ============================================================

class UltimateDrowsinessDetector:
    def __init__(self, window_size=10, drowsy_enter=40, drowsy_exit=30):
        self.buffer = deque(maxlen=window_size)
        self.drowsy_enter = drowsy_enter / 100.0
        self.drowsy_exit = drowsy_exit / 100.0
        self.current_state = 'Awake'
        self.no_face_counter = 0
        self.had_face_recently = False
        self.ear_buffer = deque(maxlen=EYE_AR_CONSEC_FRAMES)
    
    def update(self, prediction, face_detected=True, ear_value=None):
        if not face_detected:
            self.no_face_counter += 1
            
            if self.had_face_recently and self.no_face_counter > 20:
                return 'Drowsy', 1.0, True, 'HEAD_DROP'
            
            if self.no_face_counter > 60:
                self.had_face_recently = False
                self.buffer.clear()
                self.ear_buffer.clear()
            
            return self.current_state, 0.0, False, 'NO_FACE'
        
        self.had_face_recently = True
        self.no_face_counter = 0
        
        eyes_closed = False
        if ear_value is not None:
            self.ear_buffer.append(ear_value)
            
            if len(self.ear_buffer) >= EYE_AR_CONSEC_FRAMES:
                avg_ear = sum(self.ear_buffer) / len(self.ear_buffer)
                if avg_ear < EYE_AR_THRESH:
                    eyes_closed = True
                    prediction = 1
        
        self.buffer.append(prediction)
        
        if len(self.buffer) < 5:
            return 'Awake', 0.0, False, 'STARTING'
        
        weights = [1.0] * (len(self.buffer) - 3) + [2.0, 2.0, 2.0]
        weighted_drowsy = sum(p * w for p, w in zip(self.buffer, weights))
        total_weight = sum(weights)
        drowsy_ratio = weighted_drowsy / total_weight
        
        if self.current_state == 'Awake':
            if drowsy_ratio > self.drowsy_enter:
                self.current_state = 'Drowsy'
                alert = True
            else:
                alert = False
        else:
            if drowsy_ratio < self.drowsy_exit:
                self.current_state = 'Awake'
                alert = False
            else:
                alert = True
        
        if eyes_closed:
            reason = 'EYES_CLOSED'
        elif prediction == 1:
            reason = 'YAWN'
        else:
            reason = 'COMBINED'
        
        return self.current_state, drowsy_ratio, alert, reason

# ============================================================
# Main Application
# ============================================================

def main():
    print("="*70)
    print("Ultimate Drowsiness Detection - FINAL VERSION")
    print("="*70)
    
    print(f"\nLoading model: {XMODEL_PATH}")
    
    if not os.path.exists(XMODEL_PATH):
        print(f"ERROR: Model not found: {XMODEL_PATH}")
        return
    
    graph = xir.Graph.deserialize(XMODEL_PATH)
    dpu_sg = get_dpu_subgraph(graph)
    
    print("\n" + "="*70)
    print("DPU SUBGRAPH INFORMATION")
    print("="*70)
    print(f"Subgraph name: {dpu_sg.get_name()}")
    print(f"Device: {dpu_sg.get_attr('device')}")
    
    root = graph.get_root_subgraph()
    all_children = get_children_safe(root)
    print(f"\nTotal subgraphs: {len(all_children) + 1}")
    for i, sg in enumerate(all_children, 1):
        device = sg.get_attr('device') if sg.has_attr('device') else 'CPU'
        print(f"  [{i}] {sg.get_name()} - Device: {device}")
    print("="*70 + "\n")
    
    runner = vart.Runner.create_runner(dpu_sg, "run")
    
    input_tensors = runner.get_input_tensors()
    output_tensors = runner.get_output_tensors()
    
    in_t = input_tensors[0]
    out_t = output_tensors[0]
    
    in_shape = list(in_t.dims)
    out_shape = list(out_t.dims)
    
    in_np_dtype = tensor_dtype_to_numpy(in_t)
    out_np_dtype = tensor_dtype_to_numpy(out_t)
    
    print("✓ Model loaded")
    print(f"  Input: {in_shape}, dtype: {in_np_dtype}")
    print(f"  Output: {out_shape}, dtype: {out_np_dtype}")
    
    input_data = np.zeros(in_shape, dtype=in_np_dtype)
    output_data = np.zeros(out_shape, dtype=out_np_dtype)
    
    print("\nLoading dlib...")
    
    if not os.path.exists(PREDICTOR_PATH):
        print(f"ERROR: Predictor not found: {PREDICTOR_PATH}")
        return
    
    detector_dlib = dlib.get_frontal_face_detector()
    predictor = dlib.shape_predictor(PREDICTOR_PATH)
    
    LEFT_EYE = list(range(36, 42))
    RIGHT_EYE = list(range(42, 48))
    
    print("✓ dlib loaded")
    
    print(f"\nOpening camera {CAM_INDEX}...")
    cap = cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 15)
    
    if not cap.isOpened():
        print("ERROR: Cannot open camera!")
        return
    
    print("✓ Camera opened (640x480)")
    
    print(f"\nCreating video: {OUTPUT_VIDEO}")
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out_video = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, 10.0, (640, 480))
    
    if not out_video.isOpened():
        print("ERROR: Cannot create video!")
        return
    
    print("✓ Video writer ready (10 FPS, 640x480)")
    
    detector = UltimateDrowsinessDetector(WINDOW_SIZE, DROWSY_ENTER_THRESHOLD, DROWSY_EXIT_THRESHOLD)
    fps_buffer = deque(maxlen=30)
    
    print("\n" + "="*70)
    print(f"Starting detection - Real-time feedback")
    print("="*70 + "\n")
    
    t_start = time.time()
    frame_count = 0
    detection_count = 0
    
    try:
        while True:
            loop_start = time.time()
            
            ret, frame = cap.read()
            if not ret:
                break
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces_dlib = detector_dlib(gray, 0)
            
            state = 'Awake'
            drowsy_ratio = 0.0
            alert = False
            reason = 'NO_FACE'
            ear = 0.0
            
            if len(faces_dlib) == 0:
                state, drowsy_ratio, alert, reason = detector.update(0, face_detected=False)
            
            for rect in faces_dlib:
                detection_count += 1
                
                shape = predictor(gray, rect)
                
                left_eye = get_eye_landmarks(shape, LEFT_EYE)
                right_eye = get_eye_landmarks(shape, RIGHT_EYE)
                
                left_ear = eye_aspect_ratio(left_eye)
                right_ear = eye_aspect_ratio(right_eye)
                ear = (left_ear + right_ear) / 2.0
                
                x, y, w, h = rect.left(), rect.top(), rect.width(), rect.height()
                face_roi = frame[y:y+h, x:x+w]
                
                inp = preprocess_face(face_roi, in_shape, in_np_dtype)
                input_data[...] = inp
                
                job_id = runner.execute_async([input_data], [output_data])
                runner.wait(job_id)
                
                out = output_data[0].astype(np.float32)
                pred_idx = int(np.argmax(out))
                
                state, drowsy_ratio, alert, reason = detector.update(pred_idx, face_detected=True, ear_value=ear)
                
                bbox_color = COLOR_DROWSY if state == 'Drowsy' else COLOR_AWAKE
                draw_thin_bbox(frame, x, y, w, h, bbox_color, thickness=1)
                
                for (px, py) in left_eye:
                    cv2.circle(frame, (px, py), 1, COLOR_EYE_POINTS, -1)
                for (px, py) in right_eye:
                    cv2.circle(frame, (px, py), 1, COLOR_EYE_POINTS, -1)
                
                if alert:
                    draw_alert_below_face(frame, x, y, w, h, reason)
                
                pred_label = "Awake" if pred_idx == 0 else "Drowsy"
                print(f"Frame {frame_count}: EAR={ear:.3f}, State={state}, Drowsy={drowsy_ratio*100:.0f}%, Reason={reason}")
            
            dt = time.time() - loop_start
            fps = 1.0 / max(dt, 1e-6)
            fps_buffer.append(fps)
            avg_fps = np.mean(fps_buffer)
            
            draw_info_panel(frame, state, drowsy_ratio, ear, avg_fps, reason)
            
            out_video.write(frame)
            frame_count += 1
            
            elapsed = time.time() - t_start
            if elapsed > RUN_SECONDS:
                print(f"\nReached time limit ({RUN_SECONDS}s)")
                break
    
    except KeyboardInterrupt:
        print("\n\nStopped by user")
    
    except Exception as e:
        print(f"\n\nERROR: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        cap.release()
        out_video.release()
        
        elapsed = time.time() - t_start
        
        print("\n" + "="*70)
        print("DETECTION COMPLETE")
        print("="*70)
        print(f"Video saved: {OUTPUT_VIDEO}")
        print(f"Total time: {elapsed:.1f}s")
        print(f"Total frames: {frame_count}")
        print(f"Face detections: {detection_count}")
        print(f"Average FPS: {np.mean(fps_buffer):.2f}")
        print("="*70)

if __name__ == "__main__":
    main()
