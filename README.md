# 棒球 AI 應援啦啦隊 (Baseball-AI-cheerleading-squad)
## 專案背景與動機
2026 年世界棒球經典賽 (WBC) 如火如荼進行中，場邊的應援已成為跨越語言的特殊文化。為了跳脫傳統的「AI 健身教練」框架，本專案將人體骨架辨識技術（Pose Estimation）應用於賽事轉播與球迷互動，打造一套低延遲、在地化 (Edge AI) 的互動系統。透過捕捉各國球迷的專屬應援手勢，系統能即時給予充滿文化特色的「聲光回饋」，讓觀賽體驗從單向接收升級為雙向互動！

---

## 核心功能與遊戲模式
系統目前支援 2026 WBC 三大熱門參賽國的指標性動作：

### 1. 🇹🇼 台灣 (Team Taiwan) —— 「抓手腕」
* **文化意涵**：象徵「Team Taiwan」手牽手、心連心的力量。
* **觸發邏輯**：偵測左右手腕尤拉距離極近，且高度門檻高於腰部。


### 2. 🇯🇵 日本 (Samurai Japan) —— 「點茶」
* **文化意涵**：呼應傳統點茶儀式，雙關「把分數一點一點累積起來」。
* **觸發邏輯**：雙手腕垂直座標對齊 (Vertical Alignment) 且具備明顯高度落差。


### 3. 🇰🇷 韓國 (South Korea) —— 「搭飛機」
* **文化意涵**：雙臂水平展開，象徵全隊一起搭上飛往邁阿密決賽的航班。
* **觸發邏輯**：手臂六點 (肩、肘、腕) 的水平標準差分析。
(註：所有判定皆採用「肩膀寬度」進行正規化 (Normalization)，完美解決使用者與鏡頭距離不同的縮放問題。)

---

## 技術架構
本專案採用 Edge AI 邊緣運算架構，確保在網路擁塞的球場或酒吧也能順暢執行：

1. **影像擷取**：透過 USB Webcam 獲取即時影像。
2. **AI 推論核心**：使用 YOLOv8-Pose (或 HRNet)，並將模型轉換為 `.nef` 格式，部署於 Kneo Pi (KL730) 的 NPU 進行硬體加速。
3. **多線程處理 (Multi-threading)**：讀取新的 `.nef` 模型檔並啟動對應的新執行緒。
   * **AI 推論線程**：專注於 NPU 骨架點擷取。
   * **互動線程**：處理 AR 隨機圖標疊加與座標動態校正。
   * **TTS 線程**：獨立處理 Piper 語音合成，確保主畫面流暢不卡頓。

---

## 模型轉換流程 (.pt to .nef)
要將 YOLOv8 模型順利部署至 Kneron NPU，必須解決硬體對特定算子 (Operator) 支援度不佳的問題。YOLOv8 原始的 Detect Head 包含了複雜的 DFL (Distribution Focal Loss) 解碼、動態 Reshape 與 Softmax，這些算子在 Edge NPU 上執行效率極低或不被支援。本專案採取了 **「Operator 剪裁（深層斷頭）」** 策略：

1. **特徵層擷取 (Operator Pruning)**：
   * 使用自定義的 Python 腳本 (`pt2onnx_final_9_head.py`)，透過 PyTorch 的 `register_forward_hook` 攔截模型第 22 層 (Detect Head) 的特徵輸出。
   * 放棄原生的後處理層，將 3 個尺度 (P3, P4, P5) 的 `box`、`cls`、`pose` 分支獨立導出，形成一個具備 9 個輸出節點的 ONNX 模型。
2. **降級 IR 版本**：
   * 透過腳本 (`LowerIRto8.py`) 強制將 ONNX 的 IR Version 降級為 8，確保與 Kneron Docker 工具鏈的編譯環境相容。
3. **NPU 量化與編譯**：
   * 準備測試影像，使用 Kneron 工具鏈 (`onnx2nef730.py`) 進行模型推理校正 (Calibration) 與量化 (Quantization)，最終輸出為 KL730 專用的 `.nef` 模型檔。
4. **CPU 後處理接手**：
   * 在部署腳本 (`wbc_ai_cheer_assistant.py`) 中，手動使用 Python/NumPy 實作 `decode_dfl` 與 `decode_yolov8_pose_v4`。將 NPU 不擅長的座標還原、Sigmoid 運算與 NMS (Non-Maximum Suppression) 交由 CPU 處理，完美實現硬體協同運算。

---

## 專案檔案結構

專案採用模組化設計，分離核心控制、介面、遊戲邏輯與 AI 推論：

```text
Baseball-AI-cheerleading-squad/
│
├── wbc_ai_cheer_assistant.py    # 主程式
├── res/
│   └── models/
│       └── KL730/
│           └── yolov8_pose/
│               └── models_730_9_head.nef   # 存放 KL730 NEF 模型檔
│── icons/                       # 透明背景 PNG 素材庫
│       ├── Taiwan_flag.png, bubble_tea.png
│       ├── Japan_flag.png, sushi.png, tea.png
│       └── Korea_flag.png, kimchi.png
├── en_US-lessac-medium.onnx # 存放 Piper TTS onnx 語音模型
└── en_US-lessac-medium.onnx.json # 存放 Piper TTS onnx 模型設定檔
```

---

## 互動反饋設計
當系統辨識出對應手勢後，將觸發以下驚喜反饋：

* **動態 AR 視覺疊加**：利用動態 Bounding Box 計算，在使用者頭頂疊加虛擬數位國旗。除了國旗，更導入**隨機資產機制**，隨機出現珍珠奶茶、壽司、泡菜等代表性美食 PNG，增加趣味性。
* **Edge TTS 語音播報**：
    * 偵測到台灣動作 ➡️ 播放「Team Taiwan!」
    * 偵測到日本動作 ➡️ 播放「Nippon Cha!」
    * 偵測到韓國動作 ➡️ 播放「Take off Miami!」
    
---

## 執行與 Demo
**執行指令：**
```python
python wbc_ai_cheer_assistant.py --src /dev/video8
```
(請根據您的 Webcam 裝置編號更改 `--src` 參數)

**Demo 操作流程：**
1. **進入鏡像畫面**：系統開啟後會顯示鏡像畫面，方便使用者像照鏡子一樣比劃動作。
2. **執行應援動作**：
   * **比出「抓手腕」**：雙手合攏於胸前，畫面上方將隨機跳出「珍珠奶茶」或「台灣國旗」等，並播放語音：「Team Taiwan!」。
   * **比出「點茶」**：右手在左手上旋轉，畫面出現「抹茶」或「日本國旗」圖示，並播放語音：「Nippon Cha!」。
   * **比出「搭飛機」**：雙臂平舉，畫面出現「泡菜」或「韓國國旗」圖示，並播放語音：「Take off Miami!」。
3. **多人互動**：本系統支援多人同時偵測。邀請夥伴一起比出不同的動作，測試系統對不同國家 Icon 的同時渲染能力。

**關閉系統：**
按下鍵盤 `q` 鍵即可關閉系統。

https://github.com/user-attachments/assets/bf000234-cb1b-4ddd-bc21-5e389521618f

---

## 未來展望與規劃
本專案具備極佳的擴充性，未來的開發方向包含：
* **擴充全球應援語意庫**：納入更多參賽國（如墨西哥、波多黎各）的文化 Icon，打造全球應援地圖。
* **自動化賽果名次疊加**：整合即時賽事 API，決賽後切換至「名次模式」，依戰績在球迷頭頂疊加專屬金/銀/銅牌或 CHAMPION 勳章。
* **賽場互動遊戲化**：設推廣至球場外圍大螢幕，開發即時應援遊戲或虛擬球衣試穿，提升球迷數位參與感。



