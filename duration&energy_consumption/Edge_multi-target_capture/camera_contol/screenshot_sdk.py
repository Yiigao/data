import time

from device_driver.device_init import Device, logger
from device_driver.HCNetSDK import *
import datetime
import cv2
import logging
from device_driver.new_device_instance import *
device = get_device()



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


def screenshot_save_test(device, text):
    start_time = time.time()
    image_data = NET_DVR_JPEGPARA()
    image_data.wPicSize = 0xff
    image_data.wPicQuality = 0
    image_data_pointer = LPNET_DVR_JPEGPARA(image_data)
    # image_data_pointer = byref(image_data) # byref的作用在于，获取ctypes定义的变量的指针/地址
    now = datetime.datetime.now()
    file_name = now.strftime("%Y%m%d_%H%M%S")
    # sJpegPicFileName = bytes(f"E:\\zmh python + QT\\ptzagent\\image_cache\\{file_name}.jpg", "ascii")  # 这个地方可以为utf-8 也可以为ascii
    sJpegPicFileName = bytes(f"D:/pyprogramfile/dynamic_capture/img/cap\\{text}.jpg", "ascii")  # 这个地方可以为utf-8 也可以为ascii
    let = device.Objdll.NET_DVR_CaptureJPEGPicture(c_long(device.lUserID), c_long(1), image_data_pointer,
                                                   sJpegPicFileName)
    end_time = time.time()
    print('单次截图耗时',end_time - start_time)
    logging.info("截图成功！")
    return file_name

def screenshot(device, path, text):
    start_time = time.time()
    image_data = NET_DVR_JPEGPARA()
    image_data.wPicSize = 0xff
    image_data.wPicQuality = 0
    image_data_pointer = LPNET_DVR_JPEGPARA(image_data)
    # image_data_pointer = byref(image_data) # byref的作用在于，获取ctypes定义的变量的指针/地址
    now = datetime.datetime.now()
    file_name = now.strftime("%Y%m%d_%H%M%S")
    # sJpegPicFileName = bytes(f"E:\\zmh python + QT\\ptzagent\\image_cache\\{file_name}.jpg", "ascii")  # 这个地方可以为utf-8 也可以为ascii
    sJpegPicFileName = bytes(path+f"\\{text}.jpg", "ascii")  # 这个地方可以为utf-8 也可以为ascii
    let = device.Objdll.NET_DVR_CaptureJPEGPicture(c_long(device.lUserID), c_long(1), image_data_pointer,
                                                   sJpegPicFileName)
    end_time = time.time()
    print('单次截图耗时',end_time - start_time)
    logging.info("截图成功！")
    return file_name
# if __name__ == '__main__':
# screenshot(device)


def screenshot_capture(device, save_path=None, filename_prefix=None, filename_suffix=None):
    """
    截图保存函数（增强版）
    :param device: 设备对象
    :param save_path: 保存路径（相对路径或绝对路径），默认为None时使用原逻辑
    :param filename_prefix: 文件名前缀（放在最前面），默认为None
    :param filename_suffix: 文件名后缀（放在最后面），默认为None
    :return: 完整的文件路径和文件名
    """
    import os
    import datetime
    import sys
    import logging
    from ctypes import c_long

    image_data = NET_DVR_JPEGPARA()
    image_data.wPicSize = 0xff
    image_data.wPicQuality = 0
    image_data_pointer = LPNET_DVR_JPEGPARA(image_data)

    now = datetime.datetime.now()
    timestamp = now.strftime("%Y%m%d_%H%M%S")

    # 处理文件名：前缀 + 时间戳 + 后缀
    filename_parts = []
    if filename_prefix:
        filename_parts.append(filename_prefix)
    filename_parts.append(timestamp)
    if filename_suffix:
        filename_parts.append(filename_suffix)

    filename = "-".join(filename_parts) + ".jpg"

    # 如果没有前缀和后缀，使用纯时间戳
    if not filename_prefix and not filename_suffix:
        filename = f"{timestamp}.jpg"

    # 处理保存路径
    if save_path is not None:
        # 转换为绝对路径（相对于当前工作目录）
        abs_path = os.path.abspath(save_path)
        os.makedirs(abs_path, exist_ok=True)
        full_path = os.path.join(abs_path, filename)
    else:
        # 原逻辑：默认路径
        if sys.platform == "win32":
            default_path = "D:/pyprogramfile/ptz_capture_for_edge/image_save"
            logging.info(f"Win平台，自动切换文件保存路径为：{default_path}")
            os.makedirs(default_path, exist_ok=True)
            full_path = os.path.join(default_path, filename)
        else:
            default_path = "/sdcard/ptz/ptz_new_control/image_save"
            # Android平台可能不支持os.makedirs，但保留原逻辑
            full_path = f"{default_path}/{filename}"

    # 转换为字节串
    try:
        sJpegPicFileName = bytes(full_path, "utf-8")
    except UnicodeEncodeError:
        # 如果路径包含非ASCII字符，尝试使用文件系统编码
        sJpegPicFileName = full_path.encode(sys.getfilesystemencoding(), errors="replace")

    # 调用SDK截图
    result = device.Objdll.NET_DVR_CaptureJPEGPicture(
        c_long(device.lUserID),
        c_long(1),
        image_data_pointer,
        sJpegPicFileName
    )

    if result:
        logging.info(f"截图成功! 保存路径: {full_path}")
    else:
        logging.error(f"截图失败! 错误码: {result}")

    return {
        'filename': filename,
        'full_path': full_path,
        'relative_path': save_path,
        'timestamp': timestamp,
        'prefix': filename_prefix,
        'suffix': filename_suffix
    }
