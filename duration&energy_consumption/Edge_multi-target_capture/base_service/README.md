# ptz_capture_for_edge 方法适配

本目录独立提供原 PTZ 方法的建模和规划入口，未修改 `simple_capture.py` 或其他目录。

- `ptz_capture.py`：与 `simple_capture.py` 调用形式一致的建模/规划适配层。
- `_ptz_geometry.py`：从 `ptz_capture_for_edge` 的 `db927e2` 提交中裁剪的 Python 建模算法，来源为 `utils/snapshot_gsoa2_complex_geometry.py` 的 `Geometric` 分支（原 `snapshot_gsoa` 调用分支）。`9489620` 将此入口替换为 C++ HTTP 建模服务。
- `test_ptz_capture.py`：无需相机或在线服务的接口测试。

## 接口

从 Edge 项目根目录导入：

```python
from base_service import ptz_capture as ptz

models, planner, timing = ptz.build_planner_json_only(
    dets=dets,                  # [{"xyxy": [x1,y1,x2,y2], ...}, ...]
    view_dict=view,            # {"x": 水平视场角度数, "y": 垂直视场角度数}
    now_ptz=initial,           # [pan_deg, tilt_deg, SDK_zoom]
    snapshot_zoom=float(initial[2]),
    min_imaging_ratio=p.min_imaging_ratio,
    write_file=False,
)
raw, payload = ptz.request_planner(planner["targets"], initial)
path = ptz.capture_path_from_cycle(raw["coords"], initial)
# 此后继续使用原有 oth.format_coordinates、相机移动、抓拍和回位流程。
```

建模返回三元组，规划返回 `(raw, payload)`，与现有两个阶段的解包规则一致。`models` 是本方法的诊断数据（targets / satisfied），不用于 Edge 原方法的重叠区域可视化。`timing` 保留原有三个毫秒计时键。

如后续接入 `simple_capture.py`，仅替换其建模、规划及切环调用；检测器仍由现有 `static_cap` 管理。本模块不提供 `get_model()`，也不加载 YOLO、相机 SDK 或可视化库。全部目标已经满足广角成像要求时，返回只有起点的环路；必须配套使用本模块的 `capture_path_from_cycle`，结果为空抓拍列表。调用方仍负责回位。

## 配置与算法范围

- 建模完全在本地 Python 执行，不再访问 `:18080/model`。
- 规划保留原方法的 C++ GSOA 服务，默认 `http://127.0.0.1:8888/api/gsoa`。通过 `PTZ_LEGACY_PLANNER_URL` 设置地址；与 Edge 的 `PTZ_PLANNER_URL` 独立，不自动改成 `/api/gsoa/ptz`。
- 使用当前 Edge 项目的 `config.camera_config.CAMERA_CONFIG` 标定，避免误用另一台相机的参数。依赖 NumPy、requests，以及 Edge 已有的纯接口/路径工具。
- 默认最大 SDK 变焦 23，最小面积比例 0.02，框扩张系数 1.1，截面收缩系数 0。可以传入 `min_imaging_ratio`、`box_scale`、`shrink`、`z_max`、`pan_offset`、`tilt_offset`；`shrink` 是历史 Python 的截面收缩比例，不是 C++ 服务的 `mode`。
- 保留历史方法的 0.5 倍分层、去顶、双轴变焦平均、八点截面、质心及小目标最大倍率回退。它不是 Edge 的目标交集/最小覆盖建模，也不复制当前 C++ 服务硬编码的 `n=1.2, s=0.8` 参数语义。
- 画布为 2560×1440。输入框须在画布内且面积为正；`snapshot_zoom` 须与初始 PTZ 一致。SDK 负俯仰编码转换为有符号角用于建模；固定起点仍遵循现有接口的量化规则。
- 已满足比例的框跳过建模；极小框可能触发历史最大倍率回退，该回退不能保证达到要求的成像比例。非法/非有限截面及越界变焦明确报错。
- 截面 Pan 保持历史连续坐标（可能跨越 0 度），不逐顶点取模，以免把跨边界的小截面变成大区域。

## 验证

在 Edge 项目根目录运行：

```bash
python -m unittest base_service.test_ptz_capture
```

已验证 6 项离线测试：截面与序列化、空/已满足输入、BOM 响应与切环顺序、错误响应与 HTTP 失败、非法输入、小框/边界框/瘦长框。

另以固定随机种子生成 100 个检测框，在相同标定下，将裁剪实现与 `git show db927e2:utils/snapshot_gsoa2_complex_geometry.py` 中原始 `Geometric` 比较：几何类型、全部截面及质心逐值完全一致。未连接真实相机或 GSOA 服务，因此不包含硬件和在线规划验收。
