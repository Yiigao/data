from device_driver.device_init import Device, logger
from device_driver.HCNetSDK import *
import datetime
# from PyQt5 import QtWidgets
# from PyQt5.QtGui import QPixmap, QImage
# from utils.QT_thread_pool import QT_ThreadPool
import cv2
import logging

import utils
from device_driver.new_device_instance import *
device = get_device()
# pool = utils.QT_thread_pool.get_pool()


# device = Device()


def screenshot(device, Label,text):
    # print("我进到截图里了")
    # logging.info("我进到截图里了")
    image_data = NET_DVR_JPEGPARA()
    image_data.wPicSize = 0xff
    image_data.wPicQuality = 0
    image_data_pointer = LPNET_DVR_JPEGPARA(image_data)
    # image_data_pointer = byref(image_data) # byref的作用在于，获取ctypes定义的变量的指针/地址
    now = datetime.datetime.now()
    file_name = now.strftime("%Y%m%d_%H%M%S")
    # sJpegPicFileName = bytes(f"E:\\zmh python + QT\\ptzagent\\image_cache\\{file_name}.jpg", "ascii")  # 这个地方可以为utf-8 也可以为ascii
    sJpegPicFileName = bytes(f"E:\\gitDown2\\ptz-yolo\\image_cache\\{text+'-'+file_name}.jpg", "ascii")  # 这个地方可以为utf-8 也可以为ascii
    let = device.Objdll.NET_DVR_CaptureJPEGPicture(c_long(device.lUserID), c_long(1), image_data_pointer,
                                                   sJpegPicFileName)
    # if not device.Objdll.NET_DVR_CaptureJPEGPicture(c_long(device.lUserID), c_long(1),
    #                                                 image_data_pointer, sJpegPicFileName):
    #     print(f"Error: {device.Objdll.NET_DVR_GetLastError()}")
    # pool.submit("截图", device.Objdll.NET_DVR_CaptureJPEGPicture, c_long(device.lUserID), c_long(1), image_data_pointer,
    #             sJpegPicFileName)
    # raw_image_path = f"E:\\zmh python + QT\\ptzagent\\image_cache\\{file_name}.jpg"
    raw_image_path = f"E:\\gitDown2\\ptz-yolo\\image_cache\\{text+'-'+file_name}.jpg"
    image = cv2.imread(raw_image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized_image = cv2.resize(image, (640, 360))
    height, width, bytesPerComponent = resized_image.shape
    bytesPerLine = bytesPerComponent * width
    # q_image = QImage(resized_image.data, width, height, bytesPerLine, QImage.Format_RGB888).scaled(Label.width(),
    #                                                                                                Label.height())
    # Label.setPixmap(QPixmap.fromImage(q_image))
    logging.info("截图成功！")
    return raw_image_path

def screenshot_api(device, text):
    # print("我进到截图里了")
    # logging.info("我进到截图里了")
    image_data = NET_DVR_JPEGPARA()
    image_data.wPicSize = 0xff
    image_data.wPicQuality = 0
    image_data_pointer = LPNET_DVR_JPEGPARA(image_data)
    # image_data_pointer = byref(image_data) # byref的作用在于，获取ctypes定义的变量的指针/地址
    now = datetime.datetime.now()
    file_name = now.strftime("%Y%m%d_%H%M%S")
    sJpegPicFileName = bytes(f"/sdcard/ptz/ptz_new_control/image_cache/{text+'-'+file_name}.jpg", "ascii")  # 这个地方可以为utf-8 也可以为ascii
    if sys.platform == "win32":
        logger.info("Win平台，自动切换文件保存路径为：D:/pyprogramfile/ptz_capture_for_edge/image_cache")
        sJpegPicFileName = bytes(f"D:/pyprogramfile/ptz_capture_for_edge/image_cache/{text + '-' + file_name}.jpg", "ascii")
    let = device.Objdll.NET_DVR_CaptureJPEGPicture(c_long(device.lUserID), c_long(1), image_data_pointer,
                                                   sJpegPicFileName)
    raw_image_path = f"/sdcard/ptz/ptz_new_control/image_cache/{text+'-'+file_name}.jpg"
    if sys.platform == "win32":
        logger.info("Win平台，自动切换文件保存路径为：D:/pyprogramfile/ptz_capture_for_edge/image_cache")
        raw_image_path = f"D:/pyprogramfile/ptz_capture_for_edge/image_cache/{text + '-' + file_name}.jpg"
    image = cv2.imread(raw_image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    resized_image = cv2.resize(image, (640, 360))
    height, width, bytesPerComponent = resized_image.shape
    bytesPerLine = bytesPerComponent * width
    logging.info("全局场景捕获成功!")
    return raw_image_path

def screenshot_save(device, Label,text):
    # print("我进到截图里了")
    # logging.info("我进到截图里了")
    image_data = NET_DVR_JPEGPARA()
    image_data.wPicSize = 0xff
    image_data.wPicQuality = 0
    image_data_pointer = LPNET_DVR_JPEGPARA(image_data)
    # image_data_pointer = byref(image_data) # byref的作用在于，获取ctypes定义的变量的指针/地址
    now = datetime.datetime.now()
    file_name = now.strftime("%Y%m%d_%H%M%S")
    # sJpegPicFileName = bytes(f"E:\\zmh python + QT\\ptzagent\\image_cache\\{file_name}.jpg", "ascii")  # 这个地方可以为utf-8 也可以为ascii
    sJpegPicFileName = bytes(f"E:\\gitDown2\\ptz-yolo\\image_save\\{text+'-'+file_name}.jpg", "ascii")  # 这个地方可以为utf-8 也可以为ascii
    let = device.Objdll.NET_DVR_CaptureJPEGPicture(c_long(device.lUserID), c_long(1), image_data_pointer,
                                                   sJpegPicFileName)
    # if not device.Objdll.NET_DVR_CaptureJPEGPicture(c_long(device.lUserID), c_long(1),
    #                                                 image_data_pointer, sJpegPicFileName):
    #     print(f"Error: {device.Objdll.NET_DVR_GetLastError()}")
    # pool.submit("截图", device.Objdll.NET_DVR_CaptureJPEGPicture, c_long(device.lUserID), c_long(1), image_data_pointer,
    #             sJpegPicFileName)

    logging.info("截图成功！")
    return file_name

def screenshot_save_api(device, text):
    # print("我进到截图里了")
    # logging.info("我进到截图里了")
    image_data = NET_DVR_JPEGPARA()
    image_data.wPicSize = 0xff
    image_data.wPicQuality = 0
    image_data_pointer = LPNET_DVR_JPEGPARA(image_data)
    # image_data_pointer = byref(image_data) # byref的作用在于，获取ctypes定义的变量的指针/地址
    now = datetime.datetime.now()
    file_name = now.strftime("%Y%m%d_%H%M%S")
    sJpegPicFileName = bytes(f"/sdcard/ptz/ptz_new_control/image_save/{text+'-'+file_name}.jpg", "ascii")  # 这个地方可以为utf-8 也可以为ascii
    if sys.platform == "win32":
        logger.info("Win平台，自动切换文件保存路径为：D:/pyprogramfile/ptz_capture_for_edge/image_save")
        sJpegPicFileName = bytes(f"D:/pyprogramfile/ptz_capture_for_edge/image_save/{text+'-'+file_name}.jpg", "ascii")
    let = device.Objdll.NET_DVR_CaptureJPEGPicture(c_long(device.lUserID), c_long(1), image_data_pointer,
                                                   sJpegPicFileName)
    logging.info("目标图片捕获成功!")
    return file_name


def screenshot_save_test(device, Label,text):
    # print("我进到截图里了")
    # logging.info("我进到截图里了")
    image_data = NET_DVR_JPEGPARA()
    image_data.wPicSize = 0xff
    image_data.wPicQuality = 0
    image_data_pointer = LPNET_DVR_JPEGPARA(image_data)
    # image_data_pointer = byref(image_data) # byref的作用在于，获取ctypes定义的变量的指针/地址
    now = datetime.datetime.now()
    file_name = now.strftime("%Y%m%d_%H%M%S")
    # sJpegPicFileName = bytes(f"E:\\zmh python + QT\\ptzagent\\image_cache\\{file_name}.jpg", "ascii")  # 这个地方可以为utf-8 也可以为ascii
    sJpegPicFileName = bytes(f"E:\\gitDown2\\ptz-yolo\\image_test\\{text+'-'+file_name}.jpg", "ascii")  # 这个地方可以为utf-8 也可以为ascii
    let = device.Objdll.NET_DVR_CaptureJPEGPicture(c_long(device.lUserID), c_long(1), image_data_pointer,
                                                   sJpegPicFileName)
    # if not device.Objdll.NET_DVR_CaptureJPEGPicture(c_long(device.lUserID), c_long(1),
    #                                                 image_data_pointer, sJpegPicFileName):
    #     print(f"Error: {device.Objdll.NET_DVR_GetLastError()}")
    # pool.submit("截图", device.Objdll.NET_DVR_CaptureJPEGPicture, c_long(device.lUserID), c_long(1), image_data_pointer,
    #             sJpegPicFileName)

    logging.info("截图成功！")
    return file_name
# if __name__ == '__main__':
# screenshot(device)
