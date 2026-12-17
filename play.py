import tkinter as tk
from device_driver.new_device_instance import get_device
from camera_contol.play_sdk import *

device = get_device()
camera_preview = CameraPreview(device)

root = tk.Tk()
root.title("摄像头预览")
root.geometry("800x600")

video_frame = tk.Frame(root, width=800, height=600, bg="black")
video_frame.pack(fill="both", expand=True)

root.update()

hwnd = video_frame.winfo_id()
print("窗口句柄:", hwnd)

camera_preview.start_preview(hwnd, channel=1, stream_type=0, link_mode=0)

def on_close():
    try:
        camera_preview.stop_preview()
    finally:
        root.destroy()

root.protocol("WM_DELETE_WINDOW", on_close)
root.mainloop()