import os
import sys
import cv2
import kp
import numpy as np
import argparse
import time
import threading
import platform
import math
import random
import subprocess
from queue import Queue

# ------------------------------
# 1. 影像預處理與解碼工具 (保留 NPU 精準邏輯)
# ------------------------------
def letterbox(im, new_shape=(640, 640), color=(114, 114, 114)):
    shape = im.shape[:2]
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw, dh = (new_shape[1] - new_unpad[0]) / 2, (new_shape[0] - new_unpad[1]) / 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (left, top)

def decode_dfl(box_data):
    n, _ = box_data.shape
    box_data = box_data.reshape(n, 4, 16)
    weights = np.arange(16)
    exp_data = np.exp(box_data - np.max(box_data, axis=-1, keepdims=True))
    prob = exp_data / np.sum(exp_data, axis=-1, keepdims=True)
    return np.sum(prob * weights, axis=-1)

def decode_yolov8_pose_v4(raw_outputs, conf_threshold=0.25):
    strides = [8, 16, 32]
    all_boxes, all_scores, all_kpts = [], [], []
    resolutions = [80, 40, 20]
    for i, res in enumerate(resolutions):
        stride = strides[i]
        group = [data for data in raw_outputs if data.shape[3] == res]
        if len(group) < 3: continue
        box_tensor, cls_tensor, pose_tensor = None, None, None
        for t in group:
            if t.shape[1] >= 64: box_tensor = t
            elif t.shape[1] < 10: cls_tensor = t
            elif 50 <= t.shape[1] < 64: pose_tensor = t
        if box_tensor is None or cls_tensor is None or pose_tensor is None: continue
        cls_data = cls_tensor.reshape(cls_tensor.shape[1], -1).T[:, 0]
        scores = 1 / (1 + np.exp(-cls_data)); mask = scores > conf_threshold
        if not np.any(mask): continue
        _, _, h, w = box_tensor.shape
        y, x = np.mgrid[0:h, 0:w]; grid = np.stack((x, y), axis=-1).reshape(-1, 2)[mask].astype(np.float32)
        dists = decode_dfl(box_tensor.reshape(box_tensor.shape[1], -1).T[mask, :64])
        boxes = np.stack([(grid[:, 0] - dists[:, 0]) * stride, (grid[:, 1] - dists[:, 1]) * stride,
                          (grid[:, 0] + dists[:, 2]) * stride, (grid[:, 1] + dists[:, 3]) * stride], axis=1)
        kpts_raw = pose_tensor.reshape(pose_tensor.shape[1], -1).T[mask, :51].reshape(-1, 17, 3)
        kpts = np.zeros_like(kpts_raw)
        kpts[:, :, 0] = (kpts_raw[:, :, 0] * 2.0 + grid[:, 0:1]) * stride
        kpts[:, :, 1] = (kpts_raw[:, :, 1] * 2.0 + grid[:, 1:2]) * stride
        kpts[:, :, 2] = 1 / (1 + np.exp(-kpts_raw[:, :, 2]))
        all_boxes.append(boxes); all_scores.append(scores[mask]); all_kpts.append(kpts)
    return (np.vstack(all_boxes), np.concatenate(all_scores), np.vstack(all_kpts)) if all_boxes else (None, None, None)

# ------------------------------
# 2. 異步 AI 線程與 Piper TTS 線程
# ------------------------------
shared_frame = None
shared_results = None
lock = threading.Lock()
is_running = True
tts_queue = Queue()

def inference_worker(device_group, model_id, conf_thres):
    global shared_frame, shared_results, is_running
    while is_running:
        img_work = None
        with lock:
            if shared_frame is not None: img_work = shared_frame.copy()
        if img_work is None:
            time.sleep(0.005)
            continue
        img_pad, ratio, (pw, ph) = letterbox(img_work, (640, 640))
        img_565 = cv2.cvtColor(img_pad, cv2.COLOR_BGR2BGR565)
        input_desc = kp.GenericImageInferenceDescriptor(
            model_id=model_id, input_node_image_list=[kp.GenericInputNodeImage(image=img_565, image_format=kp.ImageFormat.KP_IMAGE_FORMAT_RGB565)]
        )
        kp.inference.generic_image_inference_send(device_group=device_group, generic_inference_input_descriptor=input_desc)
        raw_result = kp.inference.generic_image_inference_receive(device_group=device_group)
        outputs = []
        for node_idx in range(raw_result.header.num_output_node):
            node_data = kp.inference.generic_inference_retrieve_float_node(
                node_idx=node_idx, generic_raw_result=raw_result, channels_ordering=kp.ChannelOrdering.KP_CHANNEL_ORDERING_CHW
            )
            outputs.append(node_data.ndarray)
        outputs.sort(key=lambda x: x.shape[3], reverse=True)
        res = decode_yolov8_pose_v4(outputs, conf_threshold=conf_thres)
        with lock: shared_results = (*res, ratio, pw, ph)

def tts_worker(piper_model_path):
    """
    使用 Kneo Pi 系統指令呼叫 Piper 並以 aplay 播放，避免阻斷影像推論。
    """
    global is_running
    temp_wav = "/tmp/wbc_cheer.wav"
    while is_running:
        if not tts_queue.empty():
            text = tts_queue.get()
            print(f"[TTS 播報] 🗣️: {text}")
            # 生成語音
            cmd_gen = f'echo "{text}" | piper --model {piper_model_path} --output_file {temp_wav} > /dev/null 2>&1'
            os.system(cmd_gen)
            # 播放語音
            os.system(f'aplay {temp_wav} > /dev/null 2>&1')
        else:
            time.sleep(0.1)

# ------------------------------
# 3. WBC 手勢分類器與疊加函式
# ------------------------------
class GestureClassifier:
    def __init__(self, conf_thresh=0.4): self.conf = conf_thresh
    def get_distance(self, p1, p2): return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def predict(self, kpts):
        ls, rs = kpts[5], kpts[6]; lw, rw = kpts[9], kpts[10]; lh, rh = kpts[11], kpts[12]
        le, re = kpts[7], kpts[8]
        if ls[2] < self.conf or rs[2] < self.conf: return None
        shoulder_width = self.get_distance(ls, rs)
        if shoulder_width < 10: return None
        if lh[2] > self.conf and rh[2] > self.conf: hip_y = (lh[1] + rh[1]) / 2
        else: hip_y = max(ls[1], rs[1]) + (shoulder_width * 2.5) 

        # 台灣：抓手腕 (兩手腕靠近，高於腰部)
        if lw[2] > 0.2 and rw[2] > 0.2 and self.get_distance(lw, rw) < 0.45 * shoulder_width:
            if lw[1] < hip_y and rw[1] < hip_y: return "TW"
        
        # 韓國：搭飛機 (雙手平舉)
        if lw[2] > self.conf and rw[2] > self.conf and le[2] > self.conf and re[2] > self.conf:
            if self.get_distance(lw, rw) > 2.0 * shoulder_width:
                max_y = max(ls[1], rs[1], le[1], re[1], lw[1], rw[1])
                min_y = min(ls[1], rs[1], le[1], re[1], lw[1], rw[1])
                if (max_y - min_y) < 1.0 * shoulder_width: return "KR"
        
        # 日本：點茶 (手腕靠近中心，一高一低)
        if lw[2] > self.conf and rw[2] > self.conf:
            dx, dy = abs(lw[0] - rw[0]), abs(lw[1] - rw[1])
            if dx < 0.8 * shoulder_width and dy > 0.3 * shoulder_width:
                hip_min = min(ls[1], rs[1]) - shoulder_width
                if lw[1] > hip_min and rw[1] > hip_min and lw[1] < hip_y and rw[1] < hip_y: return "JP"
        return None

def apply_gesture_overlay(frame, icon_bgra, x, y, w, h, offset_y_ratio=0.15):
    fh, fw = frame.shape[:2]
    target_w = int(w * 0.8)
    if target_w < 10 or target_w > fw: return frame
    
    orig_h, orig_w = icon_bgra.shape[:2]
    ratio = target_w / orig_w
    target_h = int(orig_h * ratio)
    
    icon_resized = cv2.resize(icon_bgra, (target_w, target_h), interpolation=cv2.INTER_AREA)
    
    cx = int(x + (w - target_w) / 2)
    cy = int(y - target_h - (offset_y_ratio * target_h))
    
    cy = max(0, cy)
    cx = max(0, min(cx, fw - target_w))
    if cy + target_h > fh:
        target_h = fh - cy
        icon_resized = icon_resized[:target_h, :, :]

    roi = frame[cy:cy+target_h, cx:cx+target_w]
    bgr = icon_resized[:, :, :3]
    mask = icon_resized[:, :, 3] / 255.0  
    
    for c in range(0, 3):
        roi[:, :, c] = roi[:, :, c] * (1.0 - mask) + bgr[:, :, c] * mask
        
    frame[cy:cy+target_h, cx:cx+target_w] = roi
    return frame

# ------------------------------
# 4. 主程式：狀態機控制
# ------------------------------
def main():
    global shared_frame, shared_results, is_running
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', default='/dev/video8', help='Webcam source')
    parser.add_argument('-p', '--port_id', default=0, type=int, help='USB port ID')
    parser.add_argument('-m', '--model', default='./res/models/KL730/yolov8_pose/models_730_9_head.nef')
    parser.add_argument('-fw', '--firmware', default='./res/firmware/KL730/kp_firmware.tar')
    parser.add_argument('--conf', default=0.4, type=float, help='Confidence threshold')
    parser.add_argument('--piper_model', default='./res/piper/zh_TW-chiti-medium.onnx', help='Piper model path')
    args = parser.parse_args()

    # 1. 載入圖片資產
    print("[1/4] Loading Graphic Assets...")
    assets = {"TW": [], "JP": [], "KR": []}
    file_map = {
        "TW": ["icons/bubble_tea.png", "icons/pork_rice.png", "icons/Taiwan_flag.png"],
        "JP": ["icons/sushi.png", "icons/tea.png", "icons/Japan_flag.png"],
        "KR": ["icons/kimchi.png", "icons/rice.png", "icons/Korea_flag.png"]
    }
    for country, files in file_map.items():
        for file in files:
            if os.path.exists(file):
                img = cv2.imread(file, cv2.IMREAD_UNCHANGED)
                if img is not None and img.shape[2] == 4: assets[country].append(img)

    # WBC 應援語音詞庫
    tts_phrases = {
        "TW": "Team Taiwan!",
        "JP": "Nippon Cha!",
        "KR": "Take off Miami"
    }

    # 2. 啟動 NPU 與 TTS 線程
    print("[2/4] Initializing NPU and TTS...")
    device_group = kp.core.connect_devices(usb_port_ids=[args.port_id])
    kp.core.load_firmware_from_file(device_group=device_group, scpu_fw_path=args.firmware, ncpu_fw_path="")
    model_desc = kp.core.load_model_from_file(device_group=device_group, file_path=args.model)
    
    threading.Thread(target=inference_worker, args=(device_group, model_desc.models[0].id, args.conf), daemon=True).start()
    threading.Thread(target=tts_worker, args=(args.piper_model,), daemon=True).start()

    # 3. 開啟攝影機
    print(f"[3/4] Opening Camera {args.src}...")
    cap = cv2.VideoCapture(args.src)
    gesture_classifier = GestureClassifier(conf_thresh=0.4)

    # --- 畫面維持與冷卻狀態變數 ---
    active_gesture = None
    active_icon = None
    overlay_end_time = 0
    tts_cooldown_end = 0

    print("[4/4] ✅ All Systems Go! 秀出你的應援手勢吧！")
    while is_running:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1) # 鏡像處理，跳舞比手勢較直覺
        
        with lock: shared_frame = frame.copy(); results = shared_results

        current_frame_person_box = None

        if results and results[0] is not None:
            boxes, scores, kpts, ratio, pw, ph = results
            nms_boxes = []
            for b in boxes: nms_boxes.append([int(b[0]), int(b[1]), int(b[2]-b[0]), int(b[3]-b[1])])
            indices = cv2.dnn.NMSBoxes(nms_boxes, scores.tolist(), score_threshold=0.4, nms_threshold=0.45)

            if len(indices) > 0:
                indices = indices.flatten()
                for idx in indices:
                    x1, y1 = (boxes[idx][0] - pw) / ratio, (boxes[idx][1] - ph) / ratio
                    x2, y2 = (boxes[idx][2] - pw) / ratio, (boxes[idx][3] - ph) / ratio
                    w, h = x2 - x1, y2 - y1
                    current_frame_person_box = (int(x1), int(y1), int(w), int(h))
                    
                    # 畫骨架點
                    person_kpts = []
                    for kpt in kpts[idx]:
                        kx, ky, conf = kpt; orig_kx = (kx - pw)/ratio; orig_ky = (ky - ph)/ratio
                        person_kpts.append([orig_kx, orig_ky, conf])
                        if conf > 0.5: cv2.circle(frame, (int(orig_kx), int(orig_ky)), 3, (0, 255, 0), -1)

                    # 進行手勢判定
                    detected_gesture = gesture_classifier.predict(person_kpts)
                    
                    if detected_gesture and len(assets[detected_gesture]) > 0:
                        # 觸發新動作的條件：時間到了，或是換了一個國家的動作
                        if time.time() > overlay_end_time or active_gesture != detected_gesture:
                            active_gesture = detected_gesture
                            # 隨機抽取一張該國的美食或國旗
                            active_icon = random.choice(assets[detected_gesture])
                            # 鎖定這個 icon 顯示 3 秒鐘 (防閃爍)
                            overlay_end_time = time.time() + 3.0
                            
                            # 處理語音 (5秒冷卻，避免狂講話)
                            if time.time() > tts_cooldown_end:
                                tts_queue.put(tts_phrases[detected_gesture])
                                tts_cooldown_end = time.time() + 5.0

        # 如果仍在顯示鎖定時間內，且有紀錄到人體的框框，就把貼圖畫上去
        if time.time() < overlay_end_time and active_icon is not None and current_frame_person_box is not None:
            bx, by, bw, bh = current_frame_person_box
            frame = apply_gesture_overlay(frame, active_icon, bx, by, bw, bh)
            cv2.putText(frame, f"Go {active_gesture}!", (bx, by - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.imshow("WBC 2026 Edge AI Cheering Assistant", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): is_running = False; break
        
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
