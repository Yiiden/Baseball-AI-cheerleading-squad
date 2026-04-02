import torch
from ultralytics import YOLO

model = YOLO('yolov8n-pose.pt')
m = model.model
m.eval()

head = m.model[22]
raw_results = {}

def get_hook(name):
    def hook(module, input, output):
        raw_results[name] = output
    return hook

# 註冊 9 個 Hook (3 個尺度 x 3 個分支)
for i in range(3):
    head.cv2[i].register_forward_hook(get_hook(f'p{i+3}_box'))
    head.cv3[i].register_forward_hook(get_hook(f'p{i+3}_cls')) # 新增 Class 分支
    head.cv4[i].register_forward_hook(get_hook(f'p{i+3}_pose'))

class Final9HeadModel(torch.nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
    def forward(self, x):
        _ = self.base_model(x)
        # 按照 P3(box, cls, pose), P4, P5 的順序回傳
        return (raw_results['p3_box'], raw_results['p3_cls'], raw_results['p3_pose'],
                raw_results['p4_box'], raw_results['p4_cls'], raw_results['p4_pose'],
                raw_results['p5_box'], raw_results['p5_cls'], raw_results['p5_pose'])

wrapped_model = Final9HeadModel(m)
img = torch.zeros(1, 3, 640, 640)
torch.onnx.export(
    wrapped_model, img, "yolov8n_pose_final_9.onnx",
    opset_version=11, input_names=['images'], 
    output_names=['p3_box', 'p3_cls', 'p3_pose', 'p4_box', 'p4_cls', 'p4_pose', 'p5_box', 'p5_cls', 'p5_pose'],
    dynamic_axes=None
)
print("✅ 最終 9 輸出端模型導出完成！")