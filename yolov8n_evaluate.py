import json
import shutil
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import ultralytics
import yaml
from PIL import Image
from ultralytics import YOLO


def xml_to_yolo(image, class_ids, classes):
    """读取图片的同名 LabelImg XML，返回筛选后的 YOLO 标签行。"""
    xml = ET.parse(image.with_suffix(".xml")).getroot()
    with Image.open(image) as im:
        width, height = im.size
    if (width, height) != (
        int(xml.findtext("size/width")),
        int(xml.findtext("size/height")),
    ):
        raise ValueError(f"XML 尺寸与图片不一致：{image}")

    lines = []
    for obj in xml.findall("object"):
        class_id = class_ids[obj.findtext("name")]
        if class_id not in classes:
            continue
        # 保留 difficult 目标；YOLO TXT 没有 difficult 字段。
        x1, y1, x2, y2 = [
            float(obj.findtext(f"bndbox/{key}"))
            for key in ("xmin", "ymin", "xmax", "ymax")
        ]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"标注框越界或无效：{image}, {(x1, y1, x2, y2)}")
        box = (
            (x1 + x2) / (2 * width),
            (y1 + y2) / (2 * height),
            (x2 - x1) / width,
            (y2 - y1) / height,
        )
        lines.append(f"{class_id} " + " ".join(f"{v:.10f}" for v in box))
    return lines


def main():
    # ---------------- 只需修改这里 ----------------
    weights = "yolov8n.pt"
    output = Path("val")
    imgsz = 640

    # 水鸟
    image_dir = Path("D:\pyprogramfile\static_capture\标注数据\水鸟\save")
    classes = [14]
    single_cls = False
    conf = 0.1

    # 牛马
    # image_dir = Path("D:\pyprogramfile\static_capture\标注数据\牛马\save")
    # classes = [17, 19]
    # single_cls = True
    # conf = 0.05
    # ------------------------------------------------

    output.mkdir(parents=True, exist_ok=True)

    run_dir = output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir()
    model = YOLO(str(weights))
    names = model.names.copy()
    class_ids = {name: number for number, name in names.items()}
    if single_cls:
        model.model.names[0] = "target"  # 官方 single_cls 把类别映射为 0

    images = sorted(
        p
        for p in image_dir.glob("*/*")
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not images:
        raise FileNotFoundError(f"没有找到细节图：{image_dir}")
    dataset = run_dir / "dataset"
    (dataset / "images/val").mkdir(parents=True)
    (dataset / "labels/val").mkdir(parents=True)
    gt_count = 0
    manifest = []
    for index, image in enumerate(images):
        lines = xml_to_yolo(image, class_ids, classes)
        name = f"{index:04d}_{image.name}"
        shutil.copy2(image, dataset / "images/val" / name)
        (dataset / "labels/val" / Path(name).with_suffix(".txt")).write_text(
            "\n".join(lines), encoding="utf-8"
        )
        gt_count += len(lines)
        manifest.append({"file": name, "source": str(image), "objects": len(lines)})

    data_yaml = dataset / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset),
                "train": "images/val",
                "val": "images/val",
                "names": names,
            }
        ),
        encoding="utf-8",
    )
    (dataset / "image_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n{image_dir}：{len(images)} 张细节图，{gt_count} 个标注目标", flush=True)

    metrics = model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        batch=8,
        conf=conf,
        classes=classes,
        single_cls=single_cls,
        plots=False,
        save_txt=True,
        save_conf=True,
        project=str(run_dir / "results"),
        name=f"conf_{conf:g}",
    )
    result_dir = Path(metrics.save_dir)
    overall_metrics = {
        "mAP50": float(metrics.box.map50),
        "mAP50-95": float(metrics.box.map),
        "mean_precision": float(metrics.box.mp),
        "mean_recall": float(metrics.box.mr),
    }

    (result_dir / "overall_metrics.json").write_text(
        json.dumps(overall_metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    result = {
        "scene": str(image_dir),
        "conf": conf,
        "classes": classes,
        "single_cls": single_cls,
        "images": len(images),
        "xml_targets": gt_count,
        "ultralytics": ultralytics.__version__,
        "weights": str(weights),
        "imgsz": imgsz,
        "device": str(model.device),
        "official_metrics": metrics.results_dict,
        "official_summary": json.loads(metrics.to_json(decimals=6)),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)

    print(f"\n结果目录：{run_dir}")


if __name__ == "__main__":
    main()
