from device_driver.new_device_instance import *
from camera_contol import base_control_sdk, get_camera_info, screenshot_sdk
from utils import pixel_to_pt,ptz_move_cost,translate_z

device = get_device()
screenshot_sdk.screenshot(device,f"./img","yy")

# #获取当前视场角
view_dict = get_camera_info.getGisInfo(device)
print(view_dict)
#
# #获取当前ptz位置
# now_ptz = get_camera_info.pos_sdk(device)
# print(now_ptz)
#
# # 调用自动对焦
#get_camera_info.new_focus_sdk(device)
# # 转到指定位置
# pos = [0, 0, 1]
# res = base_control_sdk.gotopos_sdk(device,pos)
# # 等待摄像头转到指定位置
# get_camera_info.gotopos_sdk_sync_e(device, pos)
# # 计算所需目标放到到指定宽高所需的z
# translate_z.translate_Z(length, height, viewing_angle_dict, canvas_w=2560, canvas_h=1440)
# # 像素转pt
# pixel_to_pt.re_absoute_coordinate_test_invert(pos_now, c_x, c_y, viewing_angle_dict)
#
# # 计算ptz运动成本
# ptz_move_cost.travel_time_ptz(pA,pB)

