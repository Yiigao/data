import sys

from utils.absoute_sdk_utils_gsoa import absoute_coordinate_cvtest, gotopos_sdk, \
    gotopos_sdk_sync_e, absoute_coordinate_test_invert, focus_sdk,new_focus_sdk, getGisInfo

from base_service.screenshot_sdk import screenshot, screenshot_api, screenshot_save, screenshot_save_api
import logging
from utils.vlm_tools import *

import datetime

from PIL import Image
import os, csv, time
from utils import ptz_log
from utils.absoute_sdk_utils_gsoa import pos_sdk
from utils.spherical_count_geodesic import  solve_pt_for_image_new, dedup_spherical_mutual_best_by_image
from device_driver.new_device_instance import *
from config.logger_config import get_logger
logger = get_logger(__name__)

device = get_device()

def yolo_2k(path, classes=None, conf=0.25):
    """
    单张图片检测，返回 {'yolo': [[x1, y1, x2, y2], ...]}
    若无检测结果，返回 {'yolo': []}
    """
    model = get_model()
    results = model.predict(
        source=path,
        save=False,
        classes=classes,
        conf=conf,
        verbose=False
    )

    if not results:  # 保险：results 为空
        return {'yolo': []}

    r = results[0]
    if r.boxes is None or len(r.boxes) == 0:
        return {'yolo': []}

    return {'yolo': r.boxes.xyxy.cpu().numpy().tolist()}




def yolo_1k(path,fov_w,fov_h):
    model = get_model()
    results = model.predict(
        source=path,
        save=False,
        # classes=[0]
        # classes=[39,41]
    )
    coordinates = []
    r = {}
    for box in results[0].boxes.xyxy:
        x1, y1, x2, y2 = box.tolist()

        x1 = x1 / 1920 * fov_w
        x2 = x2 / 1920 * fov_w
        y1 = y1 / 1080 * fov_h
        y2 = y2 / 1080 * fov_h
        # print("-----", x1, y1, x2, y2)
        coordinates.append([x1, y1, x2, y2])
    print(coordinates)
    r['yolo'] = coordinates
    return r
# def absoute_sdk_find(agentfind_radioButton, textEdit, p_input,n_input,s_input,classes,conf,conf2,eps_deg,pan_offset,tilt_offset,graph_view,additional_widget):
#     if agentfind_radioButton.isChecked():
#         print(f"[系统]：gsoa寻物功能启动！")
#         text = textEdit.toPlainText()
#         now = datetime.datetime.now()
#         task_name = now.strftime("%Y%m%d_%H%M%S")
#         p_value = float(p_input.text()) if p_input else 0.1  # 转换为浮点数，若为空则默认为 0.0
#         n_value = float(n_input.text()) if n_input else 1.1  # 转换为浮点数，若为空则默认为 0.0
#         s_value = float(s_input.text()) if s_input else 0.0  # 转换为浮点数，若为空则默认为 0.0
#         conf_value = float(conf.text()) if conf else 0.25  # 转换为浮点数，若为空则默认为 0.25
#         pan_offset_value = float(pan_offset.text()) if pan_offset else 0  # 转换为浮点数，若为空则默认为 0.25
#         tilt_offset_value = float(tilt_offset.text()) if tilt_offset else 0  # 转换为浮点数，若为空则默认为 0.25
#         conf2_value = float(conf2.text()) if conf2 else 0.25  # 转换为浮点数，若为空则默认为 0.25
#         eps_deg_value = float(eps_deg.text()) if eps_deg else 1  # 转换为浮点数，若为空则默认为 0.25
#         classes_value = None
#         classes_text = classes.strip()
#
#         if classes_text:
#             try:
#                 classes_value = [int(x.strip()) for x in classes_text.split(",") if x.strip()]
#             except ValueError:
#                 print("!!!!!输入的 classes 包含非法字符，将被忽略")
#                 classes_value = None
#
#
#         print(f"[用户]：{text},{p_value}，{n_value},{s_value}")
#         pattern = r'"(.*?)"'
#         matches = re.findall(pattern, text)
#         result = {}
#         result_dict = {}
#         for match in matches:
#             result[f'{match}'] = []
#         img_path = screenshot(device, graph_view,task_name)
#         viewing_angle_dict_home = getGisInfo()
#         print("viewing_angle_dict_home:", viewing_angle_dict_home)
#         pos_now_home = pos_sdk()
#         print("pos_now_home:", pos_now_home)
#         # ✅ 基线帧
#         try:
#
#             ptz_log.append(
#                 task_name,
#                 img_path,
#                 pos_now_home[0], pos_now_home[1], pos_now_home[2],
#                 viewing_angle_dict_home['x'],
#                 viewing_angle_dict_home['y']
#             )
#         except Exception as e:
#             logging.warning(f"[PTZ-LOG] baseline 记录失败: {e}")
#
#         # img_path = "E:\\gitDown2\\ptz-yolo\\image_cache\\bb.jpg"
#         # print(f"[系统]：VLM定位功能启动！")
#         if result is not None:
#             result_dict = yolo_2k(img_path,classes_value,conf_value)
#             # result_dict['yolo']= [[1150.910888671875, 782.269287109375, 1181.991943359375, 836.65234375], [2016.16943359375, 746.2124633789062, 2057.167724609375, 840.7478637695312], [1687.605712890625, 816.017333984375, 1723.142333984375, 863.649169921875], [246.79684448242188, 691.1677856445312, 342.2312316894531, 868.4611206054688], [1540.4525146484375, 789.2045288085938, 1569.9739990234375, 864.5339965820312], [1594.966796875, 822.1109619140625, 1623.441650390625, 863.6746826171875], [1631.19287109375, 814.3516845703125, 1668.0087890625, 862.6976318359375], [1736.7877197265625, 814.9715576171875, 1771.9246826171875, 861.0521240234375], [1928.377197265625, 769.72412109375, 1956.458251953125, 846.734375], [1279.6337890625, 790.6090087890625, 1299.5, 843.3270263671875], [1856.25732421875, 793.1995849609375, 1906.40625, 867.4871826171875], [837.4951171875, 829.4021606445312, 876.3485107421875, 875.5839233398438], [1958.70751953125, 791.5006103515625, 1993.12060546875, 844.3494873046875], [1567.9110107421875, 821.352294921875, 1593.1141357421875, 863.5869140625], [1790.05859375, 797.0996704101562, 1814.54736328125, 857.7504272460938], [1769.22119140625, 812.9325561523438, 1791.6953125, 859.7997436523438], [837.19482421875, 828.8570556640625, 862.149169921875, 874.2769775390625], [710.51220703125, 755.017822265625, 724.694091796875, 782.4847412109375]]
#
#             # result_dict = yolo_1k(img_path,640,360)
#
#             print("检测器结果:",result_dict)
#             if len(result_dict['yolo'])<1:
#                 return 0
#
#             img = draw_bbox_t(img_path, result_dict)
#             # time.sleep(0.1)
#             height, width, bytesPerComponent = img.shape
#             bytesPerLine = bytesPerComponent * width
#             q_image = QImage(img.data, width, height, bytesPerLine, QImage.Format_RGB888).scaled(graph_view.width(),
#                                                                                                  graph_view.height())
#             graph_view.setPixmap(QPixmap.fromImage(q_image))
#             # time.sleep(0.1)-
#             # point_frame = NET_DVR_POINT_FRAME()
#             # center_bbox = bboxsize(result_dict)
#             # result_absoute_dict = absoute_coordinate(result_dict)
#             result_absoute_dict , pos_now = absoute_coordinate_test_invert(pos_now=pos_now_home,viewing_angle_dict=viewing_angle_dict_home,result_dict=result_dict,z_max=23,p=p_value,n=n_value,s=s_value,pan_offset_value=pan_offset_value,tilt_offset_value=tilt_offset_value)
#             # print("r_test---", r_test)
#             # img2 = draw_bbox2_t(img_path, r_test)
#             # time.sleep(0.2)
#             # height, width, bytesPerComponent = img2.shape
#             # bytesPerLine = bytesPerComponent * width
#             # q_image2 = QImage(img2.data, width, height, bytesPerLine, QImage.Format_RGB888).scaled(additional_widget.width(),
#             #                                                                                      additional_widget.height())
#             # additional_widget.setPixmap(QPixmap.fromImage(q_image2))
#             # time.sleep(0.2)
#             all_targets = []
#             print("gsoa 完毕: ",result_absoute_dict)
#             try:
#                 pos_home = pos_now
#                 z1 = 1
#                 z2 = 0
#                 for key, value in result_absoute_dict.items():
#                     print(f"开始对焦{key}！")
#                     start_time_z = time.perf_counter_ns()
#                     for i in range(len(value)):
#                         # pos = pos_sdk()
#                         # pos = pos_onvif()
#                         # print(f"当前坐标为{pos}")
#                         print("what value?" + str(value[i]))
#                         start_time = time.perf_counter_ns()
#
#                         z2 = value[i][2]
#                         # value[i][1]= value[i][1]+0.9
#                         t = gotopos_sdk_sync_e(value[i])
#                         if not t:
#                             print("gotopos_sdk_sync失败,pos:"+str(value[i]))
#                         #等待自动对焦
#                         focus_sdk(8,5,2.5)
#                         p_z = abs(z2 - z1)
#                         if p_z > 5:
#                             time.sleep(0.2)
#
#                         f_n = screenshot_save(device, graph_view,task_name)
#                         n_image_path = f"E:\\gitDown2\\ptz-yolo\\image_save\\{task_name}-{f_n}.jpg"
#                         pan_deg, tilt_deg, zoom_ratio = pos_sdk()
#                         viewing_angle_dict = getGisInfo()
#
#                         n_targets = solve_pt_for_image_new([pan_deg,tilt_deg,zoom_ratio],viewing_angle_dict,n_image_path,classes_value,conf2_value)
#                         all_targets += n_targets
#                         # ✅ 基线帧：拍完第一张后立刻记录 baseline   ← INSERT HERE (2)
#                         try:
#
#                             ptz_log.append(
#                                 task_name,
#                                 n_image_path,
#                                 pan_deg, tilt_deg, zoom_ratio,
#                                 viewing_angle_dict['x'],
#                                 viewing_angle_dict['y']
#                             )
#                         except Exception as e:
#                             logging.warning(f"[PTZ-LOG] baseline 记录失败: {e}")
#
#                         end_time = time.perf_counter_ns()
#                         u_t = end_time - start_time
#                         print("一次抓拍完成:"+str(f_n)+"用时:"+str(u_t / 1000000000)+ "-秒:")
#                         z1 = z2
#                         #二次拍摄 以防万一！！
#                         f_n = screenshot_save(device, graph_view, "2-"+task_name)
#
#                         # # pos = pos_onvif()
#                         # gotopos_onvif(pos)
#                 print("****回到home****：",pos_home)
#                 gotopos_sdk_sync_e(pos_home)
#                 focus_sdk(8,5,2.5)
#
#                 end_time_z = time.perf_counter_ns()
#                 u_t_z = end_time_z - start_time_z
#                 print("gsoa全部抓拍完成，总用时:"+str( u_t_z / 1000000000)+ "-秒:")
#                 count_start_t = time.perf_counter_ns()
#                 print("---------开始球面去重计数算法--------")
#                 print("all_targets的个数:", len(all_targets),"--内容:",all_targets)
#                 labels, groups, stats = dedup_spherical_mutual_best_by_image(all_targets, eps_deg_value)
#                 count_end_t = time.perf_counter_ns()
#                 c_t = count_end_t - count_start_t
#                 print("球面计数算法完成！用时:" + str(c_t / 1000000000) + "-秒:")
#                 print("总目标数 =", stats["C"])
#                 print("按类计数 =", stats["per_class_count"])
#                 print("类别对应目标(字典): ", groups)
#                 if len(all_targets)>0:
#                     save_crops_from_groups(groups,"E:\gitDown2\ptz-yolo\stats_images",task_name)
#
#
#                 # result_json = json.dumps(result_dict)
#                 # globals.rs = result_json
#                 # # 在QT的textEdit中显示
#                 # textEdit.setPlainText(result_json)
#                 # textEdit.setPlainText("a")
#             except Exception as e:
#                 logging.error(e)
#         time.sleep(1)
#         # screenshot(device, graph_view)
#         # 将result_dict转换为JSON字符串
#
#         return 0

def absoute_sdk_find_api(p_input,n_input,s_input,classes,conf,conf2,eps_deg,pan_offset,tilt_offset):
        print(f"[系统]：Gsoa智能抓拍功能启动！")
        logger.info("Gsoa智能抓拍功能启动!")
        # text = textEdit.toPlainText()
        now = datetime.datetime.now()
        task_name = now.strftime("%Y%m%d_%H%M%S")
        p_value = float(p_input) if p_input else 0.1  # 转换为浮点数，若为空则默认为 0.0
        n_value = float(n_input) if n_input else 1.1  # 转换为浮点数，若为空则默认为 0.0
        s_value = float(s_input) if s_input else 0.0  # 转换为浮点数，若为空则默认为 0.0
        conf_value = float(conf) if conf else 0.25  # 转换为浮点数，若为空则默认为 0.25
        pan_offset_value = float(pan_offset) if pan_offset else 0  # 转换为浮点数，若为空则默认为 0.25
        tilt_offset_value = float(tilt_offset) if tilt_offset else 0  # 转换为浮点数，若为空则默认为 0.25
        conf2_value = float(conf2) if conf2 else 0.25  # 转换为浮点数，若为空则默认为 0.25
        eps_deg_value = float(eps_deg) if eps_deg else 1  # 转换为浮点数，若为空则默认为 0.25
        classes_value = None
        classes_text = classes.strip()
        if classes_text:
            try:
                classes_value = [int(x.strip()) for x in classes_text.split(",") if x.strip()]
            except ValueError:
                print("!!!!!输入的 classes 包含非法字符，将被忽略")
                logging.info("输入的 classes 包含非法字符，将被忽略")
                classes_value = None
        img_path = screenshot_api(device, task_name)
        viewing_angle_dict_home = getGisInfo()
        print("viewing_angle_dict_home:", viewing_angle_dict_home)
        logging.info("viewing_angle_dict_home:", viewing_angle_dict_home)
        pos_now_home = pos_sdk()
        print("pos_now_home:", pos_now_home)
        logger.info("pos_now_home: %s", str(pos_now_home))
        # ✅ 基线帧
        try:
            ptz_log.append(
                task_name,
                img_path,
                pos_now_home[0], pos_now_home[1], pos_now_home[2],
                viewing_angle_dict_home['x'],
                viewing_angle_dict_home['y']
            )
        except Exception as e:
            logger.warning(f"[PTZ-LOG] baseline 记录失败: {e}")

        result_dict = yolo_2k(img_path, classes_value, conf_value)
        print("检测器结果:", result_dict)
        if len(result_dict['yolo']) < 1:
            logger.warning(f"{task_name}任务失败，未检测到目标",)
            return task_name,{},eps_deg_value
        img = draw_bbox_t(img_path, result_dict)
        # height, width, bytesPerComponent = img.shape
        # bytesPerLine = bytesPerComponent * width

        result_absoute_dict, pos_now = absoute_coordinate_test_invert(pos_now=pos_now_home,
                                                                      viewing_angle_dict=viewing_angle_dict_home,
                                                                      result_dict=result_dict, z_max=23, p=p_value,
                                                                      n=n_value, s=s_value,
                                                                      pan_offset_value=pan_offset_value,
                                                                      tilt_offset_value=tilt_offset_value)

        all_images = []
        print("gsoa 完毕: ", result_absoute_dict)
        print("result_absoute_dict:",result_absoute_dict)
        try:
            pos_home = pos_now
            z1 = 1
            z2 = 0
            for key, value in result_absoute_dict.items():
                print(f"开始对焦{key}！")
                start_time_z = time.perf_counter_ns()
                for i in range(len(value)):
                    # pos = pos_sdk()
                    # pos = pos_onvif()
                    # print(f"当前坐标为{pos}")
                    print("what value?" + str(value[i]))
                    start_time = time.perf_counter_ns()

                    z2 = value[i][2]
                    # value[i][1]= value[i][1]+0.9
                    t = gotopos_sdk_sync_e(value[i])
                    if not t:
                        print("gotopos_sdk_sync失败,pos:" + str(value[i]))
                    # 等待自动对焦
                    new_focus_sdk()
                    time.sleep(1)
                    p_z = abs(z2 - z1)
                    if p_z > 5:
                        time.sleep(0.2)

                    f_n = screenshot_save_api(device, task_name)
                    n_image_path = f"/sdcard/ptz/ptz_new_control/image_save/{task_name}-{f_n}.jpg"
                    if sys.platform == "win32":
                        n_image_path = f"D:/pyprogramfile/ptz_capture_for_edge/image_save/{task_name}-{f_n}.jpg"
                    pan_deg, tilt_deg, zoom_ratio = pos_sdk()
                    viewing_angle_dict = getGisInfo()
                    image_item = {
                        "n_image_path":n_image_path,
                        "ptz": [pan_deg, tilt_deg, zoom_ratio],
                        "viewing_angle_dict": viewing_angle_dict,
                        "classes_value": classes_value,
                        "conf2_value":conf2_value
                    }
                    all_images.append(image_item)
                    # 检测目标并获取目标pt
                    # test_start_time= time.perf_counter_ns()
                    # n_targets = solve_pt_for_image_new([pan_deg, tilt_deg, zoom_ratio], viewing_angle_dict,
                    #                                    n_image_path, classes_value, conf2_value)
                    # all_targets += n_targets
                    # test_end_time = time.perf_counter_ns()
                    # # 计算执行时间（毫秒）
                    # execution_time_ms = (test_end_time - test_start_time) / 1_000_000
                    # logger.info("单张图片检测并记录pt耗时：%s",str(execution_time_ms))
                    # ✅ 基线帧：拍完第一张后立刻记录 baseline   ← INSERT HERE (2)
                    try:

                        ptz_log.append(
                            task_name,
                            n_image_path,
                            pan_deg, tilt_deg, zoom_ratio,
                            viewing_angle_dict['x'],
                            viewing_angle_dict['y']
                        )
                    except Exception as e:
                        logger.warning(f"[PTZ-LOG] baseline 记录失败: %s",str(e))

                    end_time = time.perf_counter_ns()
                    u_t = end_time - start_time
                    print("一次抓拍完成:" + str(f_n) + "用时:" + str(u_t / 1000000000) + "-秒:")
                    z1 = z2
                    # 二次拍摄 以防万一！！
                    # f_n = screenshot_save_api(device, "2-" + task_name)
            print("****回到home****：", pos_home)
            gotopos_sdk_sync_e(pos_home)
            new_focus_sdk()

            end_time_z = time.perf_counter_ns()
            u_t_z = end_time_z - start_time_z
            print("gsoa全部抓拍完成，总用时:" + str(u_t_z / 1000000000) + "-秒:")
            return task_name,all_images,eps_deg_value
        except Exception as e:
            logging.error(e)
        time.sleep(1)
        return 0,0,0

def target_classification_count(task_name,all_images,eps_deg_value):
    # 检测目标并获取目标pt
    test_start_time= time.perf_counter_ns()
    all_targets = []
    for image_item in all_images:
        ptz = image_item["ptz"]
        n_image_path = image_item['n_image_path']
        viewing_angle_dict = image_item['viewing_angle_dict']
        classes_value = image_item['classes_value']
        conf2_value = image_item['conf2_value']
        n_targets = solve_pt_for_image_new(ptz, viewing_angle_dict,
                                       n_image_path, classes_value, conf2_value)
        all_targets += n_targets
    test_end_time = time.perf_counter_ns()
    # 计算执行时间（毫秒）
    execution_time_ms = (test_end_time - test_start_time) / 1_000_000
    logger.info("单张图片检测并记录pt耗时：%s",str(execution_time_ms))
    count_start_t = time.perf_counter_ns()
    print("---------开始球面去重计数算法--------")
    print("all_targets的个数:", len(all_targets), "--内容:", all_targets)
    labels, groups, stats = dedup_spherical_mutual_best_by_image(all_targets, eps_deg_value)
    count_end_t = time.perf_counter_ns()
    c_t = count_end_t - count_start_t
    print("球面计数算法完成！用时:" + str(c_t / 1000000000) + "-秒:")
    print("总目标数 =", stats["C"])
    print("按类计数 =", stats["per_class_count"])
    print("类别对应目标(字典): ", groups)
    if len(all_targets) > 0:
        if sys.platform == "win32":
            save_crops_from_groups(groups, "D:/pyprogramfile/ptz_capture_for_edge/stats_images", task_name)
        else:
            save_crops_from_groups(groups, "/sdcard/ptz/ptz_new_control/stats_images", task_name)

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def clamp_box(x1, y1, x2, y2, w, h):
    # 转整并夹到边界
    x1 = max(0, min(int(round(x1)), w - 1))
    y1 = max(0, min(int(round(y1)), h - 1))
    x2 = max(0, min(int(round(x2)), w - 1))
    y2 = max(0, min(int(round(y2)), h - 1))
    if x2 < x1: x1, x2 = x2, x1
    if y2 < y1: y1, y2 = y2, y1
    return x1, y1, x2, y2

def safe_stem(path: str):
    base = os.path.basename(path)
    stem, _ = os.path.splitext(base)
    return stem

def save_crops_from_groups(groups: dict,
                           root_dir: str = r"/sdcard/ptz/ptz_new_control/stats_images",
                           task_name: str = "default_task"):
    """
    groups: {classid: {key(从1起): [[x1,y1,x2,y2,classid,conf,image_path,p,t], ...]}, ...}
    目录结构:
      root_dir/
        task_name/
          classid/
            key/
              <image_stem>--<key>--<编号>.jpg
    """
    # 1) 在 root_dir 下建立 task_name 目录
    task_dir = os.path.join(root_dir, str(task_name))
    ensure_dir(task_dir)

    total_saved = 0
    failed = 0

    # 2) 遍历每个类别
    for classid, clusters in groups.items():
        class_dir = os.path.join(task_dir, str(classid))
        ensure_dir(class_dir)

        # 3) 遍历每个 key
        for key, det_list in clusters.items():
            key_dir = os.path.join(class_dir, str(key))
            ensure_dir(key_dir)

            idx_in_key = 0
            img_cache = {}

            # 4) 遍历该 key 下的检测框并裁剪保存
            for det in det_list:
                try:
                    if len(det) < 9:
                        failed += 1
                        continue

                    x1, y1, x2, y2 = det[0], det[1], det[2], det[3]
                    image_path = det[6]

                    # 打开并缓存原图
                    if image_path not in img_cache:
                        if not os.path.isfile(image_path):
                            failed += 1
                            continue
                        img_cache[image_path] = Image.open(image_path).convert("RGB")

                    img = img_cache[image_path]
                    w, h = img.size
                    x1i, y1i, x2i, y2i = clamp_box(x1, y1, x2, y2, w, h)
                    if x2i <= x1i or y2i <= y1i:
                        failed += 1
                        continue

                    crop = img.crop((x1i, y1i, x2i, y2i))
                    idx_in_key += 1
                    stem = safe_stem(image_path)
                    out_name = f"{stem}--{key}--{idx_in_key}.jpg"
                    out_path = os.path.join(key_dir, out_name)
                    crop.save(out_path, quality=95)
                    total_saved += 1

                except Exception:
                    failed += 1
                    # 如需调试可打印异常

            # 关闭缓存的图片（按 key 释放，减少内存）
            for im in img_cache.values():
                try:
                    im.close()
                except:
                    pass

    print(f"[完成] 任务 {task_name}：保存裁剪图 {total_saved} 张；失败 {failed} 张；输出目录：{task_dir}")