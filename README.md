# Multi-target PTZ capture and cross-view counting

This guide follows the manuscript section by section. Each entry links the experiment code to its recorded outputs. Start with the tables, figures, and summaries to inspect the results without running the code.

**Hardware**  Hikvision DS-2PT7D40IW-DE/C pan–tilt–zoom (PTZ) camera and an RK3528 edge device.

**Navigation**  All file links are relative to this guide. If a cloud preview disables links, download the complete folder, preserve its structure, and open `index.html` locally. The paths shown below also identify each file in the archive.

## Contents

- [4.1.1 Verification of One-Time PTZ Device Profiling](#section-4-1-1)
- [4.1.2 End-to-end performance and resource consumption](#section-4-1-2)
- [4.2.1 Evaluation of single-target layered modeling](#section-4-2-1)
- [4.2.2 Evaluation of overlap-feasible candidate generation](#section-4-2-2)
- [4.2.3 Evaluation of compact capture set organization](#section-4-2-3)
- [4.2.4 Validation of candidate generation and capture set organization](#section-4-2-4)
- [4.3 Evaluation of PTZ capture planning](#section-4-3)
- [4.4 Field evaluation of multi-target capture](#section-4-4)
- [4.5 Evaluation of cross-view counting](#section-4-5)

<a id="section-4-1-1"></a>

## 4.1.1 Verification of One-Time PTZ Device Profiling

### Pan and tilt accuracy

- **Script**  [`run_pt_angular_validation.py`](./run_pt_angular_validation.py)
- **Results**  [`pt_angular_validation_results_continuous/`](./pt_angular_validation_results_continuous/)
- **Summary**  [`pt_angular_validation_results_continuous/20261019_213515/summary.csv`](./pt_angular_validation_results_continuous/20261019_213515/summary.csv)
- **Pointing errors**  [`pt_angular_validation_results_continuous/20261019_213515/table_pointing_error.tex`](./pt_angular_validation_results_continuous/20261019_213515/table_pointing_error.tex)

### Zoom strategies

- **Script**  [`zoom_test_multi_strategy_two_aruco_roi.py`](./zoom_test_multi_strategy_two_aruco_roi.py)
- **Results**  [`zoom_test_multi_strategy/`](./zoom_test_multi_strategy/)
- **Zoom measurements**  [`zoom_test_multi_strategy/20261203_133810/zoom_results.csv`](./zoom_test_multi_strategy/20261203_133810/zoom_results.csv)
- **Zoom measurements**  [`zoom_test_multi_strategy/20261203_171631/zoom_results.csv`](./zoom_test_multi_strategy/20261203_171631/zoom_results.csv)
- **Supplementary measurements**  [`zoom_test_multi_strategy/20261203_171631/zoom_results_supplement.csv`](./zoom_test_multi_strategy/20261203_171631/zoom_results_supplement.csv)

### Capture time model

- **Script**  [`ptz_fitting_res/对比/capture_time_profiling.py`](./ptz_fitting_res/%E5%AF%B9%E6%AF%94/capture_time_profiling.py)
- **Parity and residual plot**  [`ptz_fitting_res/对比/ptz_metrics_out/fig_total_parity_residual.png`](./ptz_fitting_res/%E5%AF%B9%E6%AF%94/ptz_metrics_out/fig_total_parity_residual.png)

<a id="section-4-1-2"></a>

## 4.1.2 End-to-end performance and resource consumption

The capture program and both viewpoint planners share a parent directory for deployment. The two methods store their experimental outputs in the same results directory linked below.

### Task duration and energy consumption

- **Script**  [`duration&energy_consumption/Edge_multi-target_capture/simple_capture_v3.py`](./duration%26energy_consumption/Edge_multi-target_capture/simple_capture_v3.py)
- **Shared results**  [`duration&energy_consumption/Edge_multi-target_capture/simple_results_v3/`](./duration%26energy_consumption/Edge_multi-target_capture/simple_results_v3/)

### OGSOA-GRO viewpoint planning

- **Source directory**  [`duration&energy_consumption/ogsoa_gro/`](./duration%26energy_consumption/ogsoa_gro/)

### PTZ-NOVA viewpoint planning

- **Source directory**  [`duration&energy_consumption/ptz-nova/`](./duration%26energy_consumption/ptz-nova/)

<a id="section-4-2-1"></a>

## 4.2.1 Evaluation of single-target layered modeling

Sections 4.2.1–4.2.3 use the same script. Each section links to its corresponding table or figure.

### Table I · Single-target modeling

- **Script**  [`utils/run_capture_geometry_421_423_windows_ieee_v3_beam_timing_candidate_only_fast_keep_all_z.py`](./utils/run_capture_geometry_421_423_windows_ieee_v3_beam_timing_candidate_only_fast_keep_all_z.py)
- **Table I**  [`utils/capture_geometry_exp_ieee_beam/table_I_single_target_modeling.csv`](./utils/capture_geometry_exp_ieee_beam/table_I_single_target_modeling.csv)

<a id="section-4-2-2"></a>

## 4.2.2 Evaluation of overlap-feasible candidate generation

### Figure 2a · Overlap-feasible candidates

- **Script**  [`utils/run_capture_geometry_421_423_windows_ieee_v3_beam_timing_candidate_only_fast_keep_all_z.py`](./utils/run_capture_geometry_421_423_windows_ieee_v3_beam_timing_candidate_only_fast_keep_all_z.py)
- **Figure 2a**  [`utils/capture_geometry_exp_ieee_beam/figure_2a_candidate_results.png`](./utils/capture_geometry_exp_ieee_beam/figure_2a_candidate_results.png)

<a id="section-4-2-3"></a>

## 4.2.3 Evaluation of compact capture set organization

### Figure 2b · Compact capture sets

- **Script**  [`utils/run_capture_geometry_421_423_windows_ieee_v3_beam_timing_candidate_only_fast_keep_all_z.py`](./utils/run_capture_geometry_421_423_windows_ieee_v3_beam_timing_candidate_only_fast_keep_all_z.py)
- **Figure 2b**  [`utils/capture_geometry_exp_ieee_beam/figure_2b_snapshot_results.png`](./utils/capture_geometry_exp_ieee_beam/figure_2b_snapshot_results.png)

<a id="section-4-2-4"></a>

## 4.2.4 Validation of candidate generation and capture set organization

### Candidate generation

- **Script**  [`utils/run_candidate_validation.py`](./utils/run_candidate_validation.py)
- **Results**  [`utils/candidate_validation_results_v2/`](./utils/candidate_validation_results_v2/)
- **Manuscript table**  [`utils/candidate_validation_results_v2/paper_table.csv`](./utils/candidate_validation_results_v2/paper_table.csv)
- **Summary**  [`utils/candidate_validation_results_v2/summary.csv`](./utils/candidate_validation_results_v2/summary.csv)
- **Scene metrics**  [`utils/candidate_validation_results_v2/scene_metrics.csv`](./utils/candidate_validation_results_v2/scene_metrics.csv)

### Comparison with Merati grouping

- **Script**  [`utils/run_merati_grouping_comparison.py`](./utils/run_merati_grouping_comparison.py)
- **Results**  [`utils/merati_grouping_results_v2/`](./utils/merati_grouping_results_v2/)
- **Summary**  [`utils/merati_grouping_results_v2/summary.csv`](./utils/merati_grouping_results_v2/summary.csv)
- **Scene metrics**  [`utils/merati_grouping_results_v2/scene_metrics.csv`](./utils/merati_grouping_results_v2/scene_metrics.csv)

<a id="section-4-3"></a>

## 4.3 Evaluation of PTZ capture planning

### Planning experiments

- **Script**  [`ptz_review_experiments_formal (1).py`](./ptz_review_experiments_formal%20%281%29.py)
- **Results**  [`ptz_review_experiments/`](./ptz_review_experiments/)
- **Experimental runs**  [`ptz_review_experiments/review_v1/`](./ptz_review_experiments/review_v1/)
- **Shared scenes**  [`ptz_review_experiments/shared_scenes_v1/`](./ptz_review_experiments/shared_scenes_v1/)

### Analysis of planning results

- **Script**  [`ptz43_analysis.py`](./ptz43_analysis.py)
- **Results**  [`ptz43_output/`](./ptz43_output/)
- **Tables**  [`ptz43_output/tables43/`](./ptz43_output/tables43/)
- **Figures**  [`ptz43_output/figures43/`](./ptz43_output/figures43/)

<a id="section-4-4"></a>

## 4.4 Field evaluation of multi-target capture

### Field measurements

- **Script**  [`labelme_capture_statistics.py`](./labelme_capture_statistics.py)
- **Results**  [`像素统计/json_data/统计结果/`](./%E5%83%8F%E7%B4%A0%E7%BB%9F%E8%AE%A1/json_data/%E7%BB%9F%E8%AE%A1%E7%BB%93%E6%9E%9C/)
- **Field evaluation workbook**  [`像素统计/json_data/统计结果/field_evaluation_summary.xlsx`](./%E5%83%8F%E7%B4%A0%E7%BB%9F%E8%AE%A1/json_data/%E7%BB%9F%E8%AE%A1%E7%BB%93%E6%9E%9C/field_evaluation_summary.xlsx)

<a id="section-4-5"></a>

## 4.5 Evaluation of cross-view counting

### YOLOv8n detection on zoomed-in field images

- **Script**  [`yolov8n_evaluate.py`](./yolov8n_evaluate.py)
- **Results**  [`val/`](./val/)

Both evaluations used YOLOv8n (`yolov8n.pt`) with an input size of 640 on a CPU running Ultralytics 8.3.203. The cattle and horse evaluation pooled classes 17 and 19 into a single target class. The waterbird evaluation used class 14 (bird).

#### Validation images

| Scene | All images | With targets | Without targets | Annotated objects |
|---|---:|---:|---:|---:|
| Cattle and horses | 92 | 91 | 1 | 565 |
| Waterbirds | 349 | 337 | 12 | 2524 |
| **Total** | 441 | 428 | 13 | 3089 |

In 13 images, the targets had left the field of view by the time the camera captured the image. We retained these images as negative samples. In each summary, `images` counts all validation images and `official_summary[0].Images` matches the number with annotated targets.

#### Detection performance

| Scene | Confidence threshold | Precision | Recall | F1 | mAP@0.50 | mAP@0.50:0.95 |
|---|---:|---:|---:|---:|---:|---:|
| Cattle and horses | 0.05 | 0.9416 | 0.9137 | 0.9275 | 0.9659 | 0.7836 |
| Waterbirds | 0.10 | 0.8115 | 0.6565 | 0.7258 | 0.7680 | 0.5468 |

The metrics above follow the per-class summaries, rounded to four decimal places. The evaluation script currently selects the waterbird configuration. The adjacent commented block contains the cattle and horse settings.

**Cattle and horses**

- **Evaluation summary**  [`val/20261203_174707_452472/summary.json`](./val/20261203_174707_452472/summary.json)
- **Image manifest**  [`val/20261203_174707_452472/dataset/image_manifest.json`](./val/20261203_174707_452472/dataset/image_manifest.json)

**Waterbirds**

- **Evaluation summary**  [`val/20261203_183026_388880/summary.json`](./val/20261203_183026_388880/summary.json)
- **Image manifest**  [`val/20261203_183026_388880/dataset/image_manifest.json`](./val/20261203_183026_388880/dataset/image_manifest.json)

### Wide-view area covered by zoomed-in images

- **Script**  [`run_scene_area_coverage.py`](./run_scene_area_coverage.py)
- **Waterbirds**  [`计数数据/原始数据/水鸟/area_coverage/`](./%E8%AE%A1%E6%95%B0%E6%95%B0%E6%8D%AE/%E5%8E%9F%E5%A7%8B%E6%95%B0%E6%8D%AE/%E6%B0%B4%E9%B8%9F/area_coverage/)
- **Scene coverage**  [`计数数据/原始数据/水鸟/area_coverage/area_coverage_20261021_154319_091132/scene_area_coverage.csv`](./%E8%AE%A1%E6%95%B0%E6%95%B0%E6%8D%AE/%E5%8E%9F%E5%A7%8B%E6%95%B0%E6%8D%AE/%E6%B0%B4%E9%B8%9F/area_coverage/area_coverage_20261021_154319_091132/scene_area_coverage.csv)
- **Cattle and horses**  [`计数数据/原始数据/牛马/area_coverage/`](./%E8%AE%A1%E6%95%B0%E6%95%B0%E6%8D%AE/%E5%8E%9F%E5%A7%8B%E6%95%B0%E6%8D%AE/%E7%89%9B%E9%A9%AC/area_coverage/)
- **Scene coverage**  [`计数数据/原始数据/牛马/area_coverage/area_coverage_20261021_162010_999031/scene_area_coverage.csv`](./%E8%AE%A1%E6%95%B0%E6%95%B0%E6%8D%AE/%E5%8E%9F%E5%A7%8B%E6%95%B0%E6%8D%AE/%E7%89%9B%E9%A9%AC/area_coverage/area_coverage_20261021_162010_999031/scene_area_coverage.csv)

### Slicing aided hyper inference (SAHI) baseline

- **Script**  [`run_sahi_counting_baseline.py`](./run_sahi_counting_baseline.py)
- **Results**  [`计数数据/sahi_counting_results/`](./%E8%AE%A1%E6%95%B0%E6%95%B0%E6%8D%AE/sahi_counting_results/)
- **Baseline metrics**  [`计数数据/sahi_counting_results/scan_20261203_145513_239172/counting_metrics.csv`](./%E8%AE%A1%E6%95%B0%E6%95%B0%E6%8D%AE/sahi_counting_results/scan_20261203_145513_239172/counting_metrics.csv)

### Task-level counting errors against two manual references

- **Waterbirds**  [`Cross-View Spherical Deduplication for Category-wise Counting——bird.py`](./Cross-View%20Spherical%20Deduplication%20for%20Category-wise%20Counting%E2%80%94%E2%80%94bird.py)
- **Cattle and horses**  [`Cross-View Spherical Deduplication for Category-wise Counting——niuma.py`](./Cross-View%20Spherical%20Deduplication%20for%20Category-wise%20Counting%E2%80%94%E2%80%94niuma.py)
- **Error analysis**  [`analyze_counting_revision.py`](./analyze_counting_revision.py)
- **Counting analysis**  [`计数数据/counting_revision_results2/`](./%E8%AE%A1%E6%95%B0%E6%95%B0%E6%8D%AE/counting_revision_results2/)
- **Metrics**  [`计数数据/counting_revision_results2/analysis_20261203_145108_055653/counting_metrics_all.csv`](./%E8%AE%A1%E6%95%B0%E6%95%B0%E6%8D%AE/counting_revision_results2/analysis_20261203_145108_055653/counting_metrics_all.csv)
- **Errors by task**  [`计数数据/counting_revision_results2/analysis_20261203_145108_055653/per_task_counting_errors.csv`](./%E8%AE%A1%E6%95%B0%E6%95%B0%E6%8D%AE/counting_revision_results2/analysis_20261203_145108_055653/per_task_counting_errors.csv)
- **Observer agreement**  [`计数数据/counting_revision_results2/analysis_20261203_145108_055653/observer_agreement.csv`](./%E8%AE%A1%E6%95%B0%E6%95%B0%E6%8D%AE/counting_revision_results2/analysis_20261203_145108_055653/observer_agreement.csv)
- **SAHI metrics**  [`计数数据/sahi_counting_results/scan_20261203_145513_239172/counting_metrics.csv`](./%E8%AE%A1%E6%95%B0%E6%95%B0%E6%8D%AE/sahi_counting_results/scan_20261203_145513_239172/counting_metrics.csv)

### Cross-view association accuracy for cattle and horses

- **Script**  [`run_association_pilot_niuma.py`](./run_association_pilot_niuma.py)
- **Results**  [`计数数据/原始数据/牛马/association_batch/batch_metadata_20261023_184943_767871/`](./%E8%AE%A1%E6%95%B0%E6%95%B0%E6%8D%AE/%E5%8E%9F%E5%A7%8B%E6%95%B0%E6%8D%AE/%E7%89%9B%E9%A9%AC/association_batch/batch_metadata_20261023_184943_767871/)
- **Batch manifest**  [`计数数据/原始数据/牛马/association_batch/batch_metadata_20261023_184943_767871/batch_manifest.json`](./%E8%AE%A1%E6%95%B0%E6%95%B0%E6%8D%AE/%E5%8E%9F%E5%A7%8B%E6%95%B0%E6%8D%AE/%E7%89%9B%E9%A9%AC/association_batch/batch_metadata_20261023_184943_767871/batch_manifest.json)

## Camera setup

Set CAMERA_IP, CAMERA_USER_NAME and CAMERA_PASSWORD in the process environment before running camera scripts. Keep credentials outside Git.
Install the vendor HCNetSDK libraries under the corresponding device_driver/lib directory. Model weights, datasets and generated results are kept locally.

## 实验数据与结果

[完整实验归档（GitHub Releases）](https://github.com/Yiigao/data/releases/tag/experiments-29977f7) 包含 80,285 个文件，分为 50 个独立 ZIP。下载约 14 GB，解压后约 38 GB。直接克隆仓库只会获得代码。

- 按需下载时，请在[文件清单](https://github.com/Yiigao/data/releases/download/experiments-29977f7/manifest.tsv)中搜索原路径，再下载对应的 ZIP。
- 批量下载时，请用 Python 3.8 或以上版本运行[下载脚本](https://github.com/Yiigao/data/releases/download/experiments-29977f7/download_experiments.py)。脚本自动校验 SHA-256，重新运行会跳过已校验的文件。
- 将所有 ZIP 解压到同一个空目录，保留各包内的相对路径。
