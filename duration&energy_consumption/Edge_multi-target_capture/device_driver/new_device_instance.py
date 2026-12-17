from ultralytics import YOLO
from device_driver.device_init import Device

device = None
model =None

def get_device():
    global device
    if device is None:
        device = Device()
    return device


def get_model():
    global model
    if model is None:
        model = YOLO('yolov8n.pt')  # 模型初始化
        print("yolov8加载成功，model.names:", model.names)
    return model