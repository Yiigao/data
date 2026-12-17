import queue
import numpy as np
import cv2
from ctypes import *
from device_driver.HCNetSDK import *
from device_driver.PlayCtrl import *


# 定义底层的帧信息结构体，用于在回调中提取视频帧尺寸
# 复用项目PlayCtrl中固定宽度的帧结构，避免Linux 64位c_long改变内存布局。
SDK_FRAME_INFO = FRAME_INFO


class CameraPreview:
    def __init__(self, device):
        """
        device: 现有的 get_device() 返回对象
        """
        self.error = None
        self.device = device
        self.real_play_handle = -1
        self.play_port = c_long(-1)

        # 回调必须保活，防止被 Python 垃圾回收机制清理
        self.real_data_cb = None
        self.dec_cb = None

        # 用于向主程序传送最新解码画面的无锁队列
        self.frame_queue = queue.Queue(maxsize=1)

    def start_preview(self, hwnd=0, channel=1, stream_type=0, link_mode=0):
        """
        hwnd: 窗口句柄（传 0 代表不在 UI 上渲染，仅在后台静默解码提帧）
        channel: 通道号，IPC 一般是 1
        stream_type: 0 主码流，1 子码流
        link_mode: 0 TCP，1 UDP
        """
        if self.device.user_id < 0:
            raise RuntimeError("设备未登录")

        if self.play_port.value < 0:
            ok = self.device.play_ctrl_dll.PlayM4_GetPort(byref(self.play_port))
            if not ok:
                raise RuntimeError("PlayM4_GetPort 失败")

        preview_info = NET_DVR_PREVIEWINFO()
        preview_info.hPlayWnd = hwnd
        preview_info.lChannel = channel
        preview_info.dwStreamType = stream_type
        preview_info.dwLinkMode = link_mode
        preview_info.bBlocked = 1

        def real_data_callback(lRealHandle, dwDataType, pBuffer, dwBufSize, pUser):
            if dwBufSize <= 0:
                return

            if dwDataType == NET_DVR_SYSHEAD:
                self.device.play_ctrl_dll.PlayM4_SetStreamOpenMode(self.play_port, 0)
                opened = self.device.play_ctrl_dll.PlayM4_OpenStream(
                    self.play_port, pBuffer, dwBufSize, 1024 * 1024
                )
                if not opened:
                    self.error = "PlayM4_OpenStream 失败"
                    return

                # ====================================================
                # 解码回调：将 C++ 底层 YV12 视频流瞬间转化为 BGR 矩阵
                # ====================================================
                def dec_callback(nPort, pBuf, nSize, pFrameInfo, nUser, nReserved2):
                    frame_info = cast(pFrameInfo, POINTER(SDK_FRAME_INFO)).contents
                    # nType == 3 代表 T_YV12 视频流数据
                    if frame_info.nType == 3:
                        w = frame_info.nWidth
                        h = frame_info.nHeight

                        if w > 0 and h > 0 and w % 2 == 0 and h % 2 == 0 and nSize == (w * h * 3) // 2:
                            # 从指针映射为 numpy 数组并利用 cv2 极速转换格式
                            buf_array = cast(pBuf, POINTER(c_ubyte * nSize)).contents
                            yuv_img = np.frombuffer(buf_array, dtype=np.uint8).reshape((h * 3 // 2, w))
                            bgr_img = cv2.cvtColor(yuv_img, cv2.COLOR_YUV2BGR_YV12)

                            # 暴力顶替旧图，保证拿到的一定是最新一帧
                            if self.frame_queue.full():
                                try:
                                    self.frame_queue.get_nowait()
                                except queue.Empty:
                                    pass
                            # 回调不能阻塞SDK线程；始终只保留最新帧。
                            try:
                                self.frame_queue.put_nowait((True, bgr_img))
                            except queue.Full:
                                pass

                self.dec_cb = DECCBFUNWIN(dec_callback)
                self.device.play_ctrl_dll.PlayM4_SetDecCallBackExMend(self.play_port, self.dec_cb, None, 0, None)

                played = self.device.play_ctrl_dll.PlayM4_Play(self.play_port, hwnd)
                if not played:
                    self.error = "PlayM4_Play 失败"

            elif dwDataType == NET_DVR_STREAMDATA:
                self.device.play_ctrl_dll.PlayM4_InputData(self.play_port, pBuffer, dwBufSize)

        self.real_data_cb = REALDATACALLBACK(real_data_callback)
        self.real_play_handle = self.device.obj_dll.NET_DVR_RealPlay_V40(
            self.device.user_id, byref(preview_info), self.real_data_cb, None
        )

        if self.real_play_handle < 0:
            err = self.device.obj_dll.NET_DVR_GetLastError()
            raise RuntimeError(f"NET_DVR_RealPlay_V40 失败，错误码: {err}")
        return True

    def read(self):
        """完全模拟 OpenCV 的 read 方法，供外部 YOLO 消费"""
        try:
            return self.frame_queue.get(timeout=1.0)
        except queue.Empty:
            return False, None

    def isOpened(self):
        return self.real_play_handle >= 0

    def stop_preview(self):
        if self.real_play_handle >= 0:
            self.device.obj_dll.NET_DVR_StopRealPlay(self.real_play_handle)
            self.real_play_handle = -1

        if self.play_port.value >= 0:
            self.device.play_ctrl_dll.PlayM4_Stop(self.play_port)
            self.device.play_ctrl_dll.PlayM4_CloseStream(self.play_port)
            self.device.play_ctrl_dll.PlayM4_FreePort(self.play_port)
            self.play_port = c_long(-1)

        self.real_data_cb = None
        self.dec_cb = None
        return True

    def release(self):
        """别名，兼容 OpenCV 的 release 方法"""
        self.stop_preview()