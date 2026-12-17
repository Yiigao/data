import ctypes
import numpy as np
import cv2
import queue
from device_driver.HCNetSDK import *
from device_driver.PlayCtrl import *


# 定义底层帧信息结构体，用来识别 YV12 视频数据
class FRAME_INFO(ctypes.Structure):
    _fields_ = [
        ("nWidth", ctypes.c_long),
        ("nHeight", ctypes.c_long),
        ("nStamp", ctypes.c_long),
        ("nType", ctypes.c_long),
        ("nFrameRate", ctypes.c_long),
        ("dwFrameNum", ctypes.c_ulong)
    ]


class SDKVideoCapture:
    def __init__(self, device, channel=1, stream_type=1):
        """
        stream_type: 0为主码流，1为子码流（推荐子码流跑追踪）
        """
        self.device = device
        self.real_play_handle = -1
        self.play_port = ctypes.c_long(-1)

        # 必须要挂载到 self 上，防止回调函数被 Python 垃圾回收！
        self.real_data_cb = None
        self.dec_cb = None

        # 替代之前的多线程，用来给主程序传递最新帧
        self.q = queue.Queue(maxsize=1)

        # 立即启动流
        self._start_stream(channel, stream_type)

    def _start_stream(self, channel, stream_type):
        if self.device.user_id < 0:
            raise RuntimeError("设备未登录")

        if self.play_port.value < 0:
            self.device.play_ctrl_dll.PlayM4_GetPort(ctypes.byref(self.play_port))

        preview_info = NET_DVR_PREVIEWINFO()
        # 【极其关键】：传 0 表示不要弹窗渲染，纯粹在后台默默解码提帧！
        preview_info.hPlayWnd = 0
        preview_info.lChannel = channel
        preview_info.dwStreamType = stream_type
        preview_info.dwLinkMode = 0  # 0: TCP
        preview_info.bBlocked = 1

        def real_data_callback(lRealHandle, dwDataType, pBuffer, dwBufSize, pUser):
            if dwBufSize <= 0:
                return

            if dwDataType == NET_DVR_SYSHEAD:
                self.device.play_ctrl_dll.PlayM4_SetStreamOpenMode(self.play_port, 0)
                self.device.play_ctrl_dll.PlayM4_OpenStream(self.play_port, pBuffer, dwBufSize, 1024 * 1024)

                # ==================================================
                # 核心魔法：提取底层 YV12 裸流，闪电转换为 BGR 送给 YOLO
                # ==================================================
                def dec_callback(nPort, pBuf, nSize, pFrameInfo, nUser, nReserved2):
                    frame_info = ctypes.cast(pFrameInfo, ctypes.POINTER(FRAME_INFO)).contents

                    # nType == 3 代表这是 YV12 格式的视频帧 (屏蔽音频等杂包)
                    if frame_info.nType == 3:
                        w = frame_info.nWidth
                        h = frame_info.nHeight

                        # 确保内存大小匹配 YV12 格式 (宽高 * 1.5)
                        if nSize == (w * h * 3) // 2:
                            # 1. 指针内存强转为一维 Numpy 数组 (极低开销)
                            buf_array = ctypes.cast(pBuf, ctypes.POINTER(ctypes.c_ubyte * nSize)).contents
                            yuv_img = np.frombuffer(buf_array, dtype=np.uint8).reshape((h * 3 // 2, w))

                            # 2. 利用 OpenCV 瞬间将 YUV 转为常规的 BGR 彩色图
                            bgr_img = cv2.cvtColor(yuv_img, cv2.COLOR_YUV2BGR_YV12)

                            # 3. 塞进队列替换旧图
                            if self.q.full():
                                try:
                                    self.q.get_nowait()
                                except queue.Empty:
                                    pass
                            self.q.put((True, bgr_img))

                self.dec_cb = DECCBFUNWIN(dec_callback)
                self.device.play_ctrl_dll.PlayM4_SetDecCallBackExMend(self.play_port, self.dec_cb, None, 0, None)

                # 启动后台解码播放（依然不传句柄）
                self.device.play_ctrl_dll.PlayM4_Play(self.play_port, 0)

            elif dwDataType == NET_DVR_STREAMDATA:
                self.device.play_ctrl_dll.PlayM4_InputData(self.play_port, pBuffer, dwBufSize)

        self.real_data_cb = REALDATACALLBACK(real_data_callback)

        self.real_play_handle = self.device.obj_dll.NET_DVR_RealPlay_V40(
            self.device.user_id,
            ctypes.byref(preview_info),
            self.real_data_cb,
            None
        )

        if self.real_play_handle < 0:
            print("SDK 流启动失败！")

    def read(self):
        """完全模拟 OpenCV 的 read 方法"""
        try:
            ret, frame = self.q.get(timeout=1.0)
            return ret, frame
        except queue.Empty:
            return False, None

    def isOpened(self):
        return self.real_play_handle >= 0

    def release(self):
        if self.real_play_handle >= 0:
            self.device.obj_dll.NET_DVR_StopRealPlay(self.real_play_handle)
            self.real_play_handle = -1
        if self.play_port.value >= 0:
            self.device.play_ctrl_dll.PlayM4_Stop(self.play_port)
            self.device.play_ctrl_dll.PlayM4_CloseStream(self.play_port)
            self.device.play_ctrl_dll.PlayM4_FreePort(self.play_port)
            self.play_port = ctypes.c_long(-1)