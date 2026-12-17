# -*- coding: utf-8 -*-
"""100次JPEG采集计时；放在原项目根目录，通过PyCharm运行。
沿用 screenshot_sdk 中的 JPEG 结构和原函数参数：通道1、尺寸0xff、质量0。
仅计 NET_DVR_CaptureJPEGPicture 调用至返回；图像解码验证在计时外。
全程不转动、不变焦、不发对焦指令。请先按实际任务设置相机并等待稳定。
"""
import csv
import ctypes
import json
import os
import statistics
import time
from datetime import datetime

# ================= 顶部配置 =================
NUM_TRIALS = 100
CHANNEL = 1
PIC_SIZE = 0xff
PIC_QUALITY = 0
BETWEEN_TRIALS_S = 0.3
OUTPUT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'image_acquisition_time_results')


def statistics_ms(values):
    if not values:
        return dict(n=0, mean_ms=None, sample_sd_ms=None,
                    median_ms=None, min_ms=None, max_ms=None)
    return dict(n=len(values), mean_ms=statistics.mean(values),
                sample_sd_ms=statistics.stdev(values) if len(values) > 1 else None,
                median_ms=statistics.median(values), min_ms=min(values), max_ms=max(values))


def capture_once(device, sdk, cv2, filename):
    para = sdk.NET_DVR_JPEGPARA()
    para.wPicSize = PIC_SIZE
    para.wPicQuality = PIC_QUALITY
    pointer = sdk.LPNET_DVR_JPEGPARA(para)
    # 与原函数一致，ASCII路径；构造参数在计时外完成。
    path_bytes = filename.encode('ascii')
    user_id = ctypes.c_long(device.lUserID)
    channel = ctypes.c_long(CHANNEL)
    result = None
    error = ''
    start = time.perf_counter_ns()
    try:
        result = device.Objdll.NET_DVR_CaptureJPEGPicture(
            user_id, channel, pointer, path_bytes)
    except Exception as exc:
        end = time.perf_counter_ns()
        error = repr(exc)
    else:
        end = time.perf_counter_ns()
    elapsed_ms = (end - start) / 1_000_000.0
    returned = result.value if hasattr(result, 'value') else result
    success = returned == 1
    exists = os.path.isfile(filename)
    size_bytes = os.path.getsize(filename) if exists else 0
    image_ok = False
    width = height = None
    # 只验证本次唯一文件，不重试、不补拍、不将解码时间计入采集调用时间。
    if exists and size_bytes > 0:
        try:
            image = cv2.imread(filename)
            if image is not None and image.size > 0:
                height, width = map(int, image.shape[:2])
                image_ok = True
        except Exception as exc:
            error = error or repr(exc)
    if error:
        status = 'exception'
    elif not success:
        status = 'sdk_failure'
        try:
            error = 'SDK error: ' + str(device.Objdll.NET_DVR_GetLastError())
        except Exception:
            pass
    elif not image_ok:
        status = 'image_verification_failed'
    else:
        status = 'valid'
    return dict(capture_ms=elapsed_ms, sdk_return=repr(returned),
                status=status, file_exists=exists, file_bytes=size_bytes,
                image_readable=image_ok, width=width, height=height,
                image_path=filename, error=error)


def main():
    import cv2
    from device_driver.new_device_instance import get_device
    from camera_contol import screenshot_sdk, get_camera_info

    out = os.path.join(OUTPUT_ROOT, datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    images = os.path.join(out, 'images')
    try:
        os.path.abspath(images).encode('ascii')
    except UnicodeEncodeError:
        raise RuntimeError('原SDK接口使用ASCII路径，请将OUTPUT_ROOT改为纯英文路径。')
    os.makedirs(images, exist_ok=True)
    device = get_device()
    initial_ptz = get_camera_info.pos_sdk(device)
    if initial_ptz is not None:
        initial_ptz = [float(v) for v in initial_ptz[:3]]
    rows = []
    termination = 'completed'
    fields = ['trial_id', 'capture_ms', 'sdk_return', 'status', 'file_exists',
              'file_bytes', 'image_readable', 'width', 'height', 'image_path', 'error']
    print('当前PTZ:', initial_ptz)
    print('固定PTZ，测量%d次；不进行检测、对焦或云端传输。' % NUM_TRIALS)
    print('计时：底层JPEG采集调用开始至返回；读取图像验证在计时外。')
    print('结果目录:', out)
    try:
        with open(os.path.join(out, 'trials.csv'), 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for i in range(1, NUM_TRIALS + 1):
                filename = os.path.join(images, 'capture_%03d.jpg' % i)
                row = capture_once(device, screenshot_sdk, cv2, filename)
                row['trial_id'] = i
                rows.append(row)
                writer.writerow(row)
                f.flush()
                print('[%03d/%03d] 采集=%.3f ms；状态=%s；尺寸=%sx%s' %
                      (i, NUM_TRIALS, row['capture_ms'], row['status'],
                       row['width'], row['height']))
                if i < NUM_TRIALS:
                    time.sleep(BETWEEN_TRIALS_S)
    except KeyboardInterrupt:
        termination = 'interrupted'
        print('手动停止，保存已完成记录。')
    except Exception as exc:
        termination = 'exception: ' + repr(exc)
        print(termination)
    finally:
        valid = [r['capture_ms'] for r in rows if r['status'] == 'valid']
        statuses = {s: sum(r['status'] == s for r in rows)
                    for s in sorted({r['status'] for r in rows})}
        summary = dict(measurement='NET_DVR_CaptureJPEGPicture call-to-return',
                       units='milliseconds', planned_trials=NUM_TRIALS,
                       recorded_trials=len(rows), initial_ptz=initial_ptz,
                       channel=CHANNEL, pic_size=PIC_SIZE, pic_quality=PIC_QUALITY,
                       between_trials_s=BETWEEN_TRIALS_S, termination=termination,
                       status_counts=statuses,
                       all_attempts=statistics_ms([r['capture_ms'] for r in rows]),
                       valid_captures=statistics_ms(valid),
                       dimensions=sorted({(r['width'], r['height']) for r in rows
                                          if r['status'] == 'valid'}),
                       note='无预热剔除；失败不补拍；仅完整可读且SDK成功的图像进入valid统计；解码、等待间隔不计入耗时。')
        with open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        stat = summary['valid_captures']
        print('有效图像数:', stat['n'], '/', len(rows))
        if stat['n']:
            sd = '%.3f' % stat['sample_sd_ms'] if stat['sample_sd_ms'] is not None else 'NA'
            print('均值=%.3f ms；样本SD=%s ms；最大值=%.3f ms' %
                  (stat['mean_ms'], sd, stat['max_ms']))
        print('结果已保存:', out)


if __name__ == '__main__':
    main()
