# -*- coding: utf-8 -*-
"""SDK发送接口调用耗时测试，在原项目根目录通过PyCharm直接运行。

读取 gotopos_sdk_test 内部保存的 last_ptz_command_time_s。
计时严格包围 NET_DVR_SetDVRConfig，不包含参数编码；不是电机启动延迟。
位置读取、到位等待、输出、保存文件都在计时区间外。
"""
import csv
import json
import math
import os
import statistics
import time
from datetime import datetime

# ================= 配置 =================
NUM_TRIALS = 100
PAN_STEP_DEG = 5.0              # 初始位置与初始pan+5度之间往返
POLL_SECONDS = 0.05
ARRIVAL_TIMEOUT_S = 20.0
STABLE_SECONDS = 0.3
PAN_TOL_DEG = 0.3
TILT_TOL_DEG = 0.3
ZOOM_TOL = 0.2
BETWEEN_TRIALS_S = 0.3
RESTORE_INITIAL = True
OUTPUT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'sdk_call_time_results')


def circular_difference(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def read_position(info, device):
    pos = info.pos_sdk(device)
    if pos is None or len(pos) < 3:
        raise RuntimeError('PTZ位置读取失败')
    p, t, z = map(float, pos[:3])
    if not all(math.isfinite(v) for v in (p, t, z)):
        raise RuntimeError('无效PTZ读数')
    if t > 180.0:
        t -= 360.0
    return [p % 360.0, t, z]


def timed_send(control, device, target):
    payload = list(target)
    # 每次调用前清空，避免误用上一次调用留下的测量值。
    device.last_ptz_command_time_s = None
    device.last_ptz_command_result = None
    result = None
    elapsed_ms = None
    try:
        if callable(getattr(control, 'gotopos_sdk_test', None)):
            result = control.gotopos_sdk_test(device, payload)
        elif callable(getattr(device, 'gotopos_sdk_test', None)):
            result = device.gotopos_sdk_test(payload)
        else:
            raise AttributeError('请先将gotopos_sdk_test加入base_control_sdk模块或设备类')
        seconds = device.last_ptz_command_time_s
        if seconds is None or not math.isfinite(float(seconds)) or float(seconds) < 0:
            raise RuntimeError('新函数未保存有效的last_ptz_command_time_s')
        elapsed_ms = float(seconds) * 1000.0
        sdk_result = device.last_ptz_command_result
        if sdk_result is None:
            raise RuntimeError('新函数未保存last_ptz_command_result')
        status = 'returned' if int(sdk_result) == 1 else 'reported_failure'
        return elapsed_ms, repr(result), status, ''
    except Exception as exc:
        return elapsed_ms, repr(result), 'exception', repr(exc)


def wait_arrival(info, device, target):
    start = time.perf_counter()
    stable_since = None
    last = None
    last_error = ''
    while time.perf_counter() - start < ARRIVAL_TIMEOUT_S:
        try:
            last = read_position(info, device)
        except Exception as exc:
            last_error = repr(exc)
            stable_since = None
            time.sleep(POLL_SECONDS)
            continue
        within = (circular_difference(last[0], target[0]) <= PAN_TOL_DEG
                  and abs(last[1] - target[1]) <= TILT_TOL_DEG
                  and abs(last[2] - target[2]) <= ZOOM_TOL)
        now = time.perf_counter()
        if within:
            if stable_since is None:
                stable_since = now
            if now - stable_since >= STABLE_SECONDS:
                return True, last, ''
        else:
            stable_since = None
        time.sleep(POLL_SECONDS)
    return False, last, '到位等待超时；' + last_error


def describe(values):
    if not values:
        return dict(n=0, mean_ms=None, sample_sd_ms=None, median_ms=None,
                    min_ms=None, max_ms=None)
    return dict(n=len(values), mean_ms=statistics.mean(values),
                sample_sd_ms=statistics.stdev(values) if len(values) > 1 else None,
                median_ms=statistics.median(values), min_ms=min(values), max_ms=max(values))


def main():
    from device_driver.new_device_instance import get_device
    from camera_contol import base_control_sdk, get_camera_info

    device = get_device()
    initial = read_position(get_camera_info, device)
    alternate = [(initial[0] + PAN_STEP_DEG) % 360.0, initial[1], initial[2]]
    out = os.path.join(OUTPUT_ROOT, datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    os.makedirs(out, exist_ok=True)
    rows = []
    restore_result = None
    termination = 'completed'
    fields = ['trial_id', 'start_ptz', 'target_ptz', 'sdk_call_ms',
              'return_value', 'call_status', 'arrived', 'final_ptz', 'error']
    print('初始PTZ:', initial)
    print('往返位置:', initial, '<->', alternate)
    print('读取函数内部底层NET_DVR_SetDVRConfig调用耗时；等待到位不计入。')
    print('结果目录:', out)
    try:
        with open(os.path.join(out, 'trials.csv'), 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for i in range(1, NUM_TRIALS + 1):
                target = alternate if i % 2 else list(initial)
                before = read_position(get_camera_info, device)
                elapsed, ret, status, error = timed_send(base_control_sdk, device, target)
                # 从这里开始的任何等待/读取/日志都不进入SDK调用耗时。
                if status == 'returned':
                    arrived, final, wait_error = wait_arrival(get_camera_info, device, target)
                else:
                    arrived, final, wait_error = False, None, ''
                row = dict(trial_id=i, start_ptz=json.dumps(before),
                           target_ptz=json.dumps(target), sdk_call_ms=elapsed,
                           return_value=ret, call_status=status, arrived=arrived,
                           final_ptz=json.dumps(final), error='; '.join(
                               x for x in [error, wait_error] if x))
                rows.append(row)
                writer.writerow(row)
                f.flush()
                elapsed_text = '%.3f' % elapsed if elapsed is not None else 'NA'
                print('[%02d/%02d] SDK调用=%s ms；返回=%s；到位=%s' %
                      (i, NUM_TRIALS, elapsed_text, ret, arrived))
                if status != 'returned' or not arrived:
                    termination = 'stopped_after_call_or_arrival_failure'
                    print('本次异常已保留，停止后续测试，不补测替换。')
                    break
                time.sleep(BETWEEN_TRIALS_S)
    except KeyboardInterrupt:
        termination = 'interrupted'
        print('手动停止。')
    except Exception as exc:
        termination = 'exception: ' + repr(exc)
        print(termination)
    finally:
        if RESTORE_INITIAL:
            try:
                _, ret, status, error = timed_send(base_control_sdk, device, initial)
                arrived, final, wait_error = wait_arrival(get_camera_info, device, initial)
                restore_result = dict(return_value=ret, call_status=status,
                                      arrived=arrived, error=error or wait_error)
                print('恢复初始PTZ:', '成功' if arrived else '未确认到位')
            except Exception as exc:
                restore_result = dict(error=repr(exc))
                print('恢复失败:', repr(exc))
        all_returned = [r['sdk_call_ms'] for r in rows if r['call_status'] == 'returned']
        confirmed = [r['sdk_call_ms'] for r in rows
                     if r['call_status'] == 'returned' and r['arrived']]
        summary = dict(
            measurement='NET_DVR_SetDVRConfig call-to-return; internally timed by gotopos_sdk_test',
            units='milliseconds', initial_ptz=initial, alternate_ptz=alternate,
            planned_trials=NUM_TRIALS, recorded_trials=len(rows), termination=termination,
            all_normally_returned_calls=describe(all_returned),
            calls_with_confirmed_arrival=describe(confirmed), restore=restore_result,
            note='全部正式记录保留；无预热剔除；准备/恢复调用不进入统计；该时间不是机械启动延迟。')
        with open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        stat = summary['calls_with_confirmed_arrival']
        if stat['n']:
            print('有效调用数:', stat['n'])
            print('均值=%.3f ms，样本SD=%s ms，最大值=%.3f ms' %
                  (stat['mean_ms'], '%.3f' % stat['sample_sd_ms']
                   if stat['sample_sd_ms'] is not None else 'NA', stat['max_ms']))
        print('结果已保存:', out)


if __name__ == '__main__':
    main()
