# -*- coding: utf-8 -*-
import json
import os
import time
from pathlib import Path
from PIL import Image

# =========================
# PyCharm / Windows 直接运行时，在这里改参数
# =========================
TASK_NAME = "default_task"
IMAGE_DIR = r"C:/Users\gaoyi/Desktop/data/分类01/123"          # 改成你的图片文件夹
CLASSES_VALUE = [0,14]              # 例如 [39]；全部类别填 None
CONF_VALUE = 0.25
EPS_DEG_VALUE = 0.9
SAVE_ROOT_DIR = r"D:\pyprogramfile\static_capture\stats_images"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


from utils.spherical_count_geodesic import solve_pt_for_image_new, dedup_spherical_mutual_best_by_image
from device_driver.new_device_instance import get_device,get_model


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def clamp_box(x1, y1, x2, y2, w, h):
    x1 = max(0, min(int(round(x1)), w - 1))
    y1 = max(0, min(int(round(y1)), h - 1))
    x2 = max(0, min(int(round(x2)), w - 1))
    y2 = max(0, min(int(round(y2)), h - 1))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def safe_stem(path: str):
    base = os.path.basename(path)
    stem, _ = os.path.splitext(base)
    return stem


def save_crops_from_groups(groups: dict, root_dir: str = SAVE_ROOT_DIR, task_name: str = "default_task"):
    task_dir = os.path.join(root_dir, str(task_name))
    ensure_dir(task_dir)

    total_saved = 0
    failed = 0

    for classid, clusters in groups.items():
        class_dir = os.path.join(task_dir, str(classid))
        ensure_dir(class_dir)

        for key, det_list in clusters.items():
            key_dir = os.path.join(class_dir, str(key))
            ensure_dir(key_dir)

            idx_in_key = 0
            img_cache = {}

            for det in det_list:
                try:
                    if len(det) < 9:
                        failed += 1
                        continue

                    x1, y1, x2, y2 = det[0], det[1], det[2], det[3]
                    image_path = det[6]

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

            for im in img_cache.values():
                try:
                    im.close()
                except Exception:
                    pass

    print(f"[完成] 任务 {task_name}：保存裁剪图 {total_saved} 张；失败 {failed} 张；输出目录：{task_dir}")


def collect_images_from_dir(image_dir: str):
    image_dir = str(image_dir)
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"图片目录不存在: {image_dir}")

    paths = []
    for name in sorted(os.listdir(image_dir)):
        p = os.path.join(image_dir, name)
        if os.path.isfile(p) and Path(p).suffix.lower() in IMAGE_SUFFIXES:
            paths.append(os.path.abspath(p))

    if not paths:
        raise FileNotFoundError(f"目录中没有找到图片文件: {image_dir}")
    return paths


def get_current_view_and_ptz():
    from camera_contol import get_camera_info

    device = get_device()
    view_dict = get_camera_info.getGisInfo(device)
    print("当前视场角:", view_dict)

    now_ptz = get_camera_info.pos_sdk(device)
    print("当前 PTZ:", now_ptz)

    if isinstance(now_ptz, dict):
        pan = now_ptz.get("p", now_ptz.get("pan", now_ptz.get("x")))
        tilt = now_ptz.get("t", now_ptz.get("tilt", now_ptz.get("y")))
        zoom = now_ptz.get("z", now_ptz.get("zoom", now_ptz.get("ratio", 1.0)))
        now_ptz = [pan, tilt, zoom]
    elif isinstance(now_ptz, (tuple, list)):
        now_ptz = list(now_ptz)
        if len(now_ptz) == 2:
            now_ptz = [now_ptz[0], now_ptz[1], 1.0]
        elif len(now_ptz) < 2:
            raise RuntimeError(f"pos_sdk(device) 返回值格式异常: {now_ptz}")
    else:
        raise RuntimeError(f"pos_sdk(device) 返回值格式不支持: {type(now_ptz)} -> {now_ptz}")

    if not isinstance(view_dict, dict):
        raise RuntimeError(f"getGisInfo(device) 返回值格式不支持: {type(view_dict)} -> {view_dict}")

    return now_ptz, view_dict


def build_all_images(image_dir: str, classes_value=None, conf2_value: float = 0.25):
    image_paths = collect_images_from_dir(image_dir)
    now_ptz, view_dict = get_current_view_and_ptz()

    all_images = []
    for image_path in image_paths:
        all_images.append({
            "ptz": now_ptz,
            "n_image_path": image_path,
            "viewing_angle_dict": view_dict,
            "classes_value": classes_value,
            "conf2_value": conf2_value,
        })
    return all_images


def target_classification_count(task_name, all_images, eps_deg_value):
    test_start_time = time.perf_counter_ns()
    all_targets = []
    for image_item in all_images:
        ptz = image_item["ptz"]
        n_image_path = image_item["n_image_path"]
        viewing_angle_dict = image_item["viewing_angle_dict"]
        classes_value = image_item["classes_value"]
        conf2_value = image_item["conf2_value"]
        n_targets = solve_pt_for_image_new(ptz, viewing_angle_dict, n_image_path, classes_value, conf2_value)
        all_targets += n_targets

    test_end_time = time.perf_counter_ns()
    execution_time_ms = (test_end_time - test_start_time) / 1_000_000
    print("单张图片检测并记录pt耗时：", str(execution_time_ms), "ms")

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
        save_crops_from_groups(groups, SAVE_ROOT_DIR, task_name)

    return labels, groups, stats, all_targets


def save_summary(task_name: str, stats: dict, groups: dict, all_targets: list):
    ensure_dir(SAVE_ROOT_DIR)
    summary_path = os.path.join(SAVE_ROOT_DIR, f"{task_name}_summary.json")
    payload = {
        "task_name": task_name,
        "stats": stats,
        "groups": groups,
        "all_targets_count": len(all_targets),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("统计摘要已保存到:", summary_path)


def main():
    print("=" * 60)
    print("开始执行单文件夹图片分类计数")
    print("图片目录:", IMAGE_DIR)
    print("任务名:", TASK_NAME)
    print("类别过滤:", CLASSES_VALUE)
    print("置信度阈值:", CONF_VALUE)
    print("球面去重阈值 eps_deg:", EPS_DEG_VALUE)
    print("裁剪保存目录:", SAVE_ROOT_DIR)
    print("=" * 60)

    all_images = build_all_images(IMAGE_DIR, CLASSES_VALUE, CONF_VALUE)
    labels, groups, stats, all_targets = target_classification_count(TASK_NAME, all_images, EPS_DEG_VALUE)
    save_summary(TASK_NAME, stats, groups, all_targets)
    return labels, groups, stats, all_targets


if __name__ == "__main__":
    main()