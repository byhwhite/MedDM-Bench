# 复现

脚本的ROOT由其所在scripts目录推导。将code内脚本放在本项目scripts目录（原项目已包含同版本）；默认输出runs/traditional-baselines-20261109-v1。

本次主要依赖：Python3.10、numpy1.24.4、scipy1.10.1、scikit-learn1.7.0、pandas2.3.0、joblib1.5.1、CatBoost1.2.8；图像推理使用envs/agent-seg中的torch2.5.1+cu124、torchvision0.20.1+cu124、TorchXRayVision1.5.7、scikit-image0.25.2。实际在CPU执行，未提交MLFlow任务。

输入与模型权重路径及SHA256见audit。CatBoost安装在运行目录deps，训练脚本显式使用它。重跑训练请先将WORK改为新的可写目录；prepare、评分等分析步骤使用同一WORK。不要删除或覆盖现有checkpoint。已有结果的verification可直接复跑。

```bash
OPENBLAS_NUM_THREADS=1 python scripts/traditional_baselines_common.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_traditional_tabular.py --task ed_critical
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_traditional_tabular.py --task ed_return_72h
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_traditional_tabular.py --task inp_death
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_traditional_tabular.py --task inp_icu_after_24h
OPENBLAS_NUM_THREADS=1 envs/agent-seg/bin/python scripts/run_traditional_cxr.py --threads 8
OPENBLAS_NUM_THREADS=1 python scripts/score_traditional_baselines.py --part risk
OPENBLAS_NUM_THREADS=1 python scripts/score_traditional_baselines.py --part cxr
OPENBLAS_NUM_THREADS=1 python scripts/traditional_cxr_operating.py
OPENBLAS_NUM_THREADS=1 python scripts/verify_traditional_baselines.py
OPENBLAS_NUM_THREADS=1 python scripts/package_traditional_baselines.py
```

在交付包目录运行`pdflatex -interaction=nonstopmode -halt-on-error supplement.tex`两次即可编译英文表格PDF。该PDF是独立补充说明，不是修改后的8页主论文。
