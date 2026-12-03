# 方法与软件来源

- CART实现参照：[MIMIC-IV-ED benchmark固定提交](https://github.com/nliulab/mimic4ed-benchmark/blob/091ed6f7ee6b94437766044cd38672fcdc504f52/Benchmark_scripts/helpers.py)，add_score_CART。来源文件SHA256记录于验证文件。
- [MIMIC-IV-ED benchmark论文](https://doi.org/10.1038/s41597-022-01782-9)。CART用于本任务的参照不代表原开发终点与本文终点完全相同。
- [TorchXRayVision权重定义与模型实现](https://github.com/mlmed/torchxrayvision/blob/main/torchxrayvision/models.py)。实际使用本地1.5.7版本和固定权重哈希。
- [CatBoost官方参数文档](https://catboost.ai/docs/en/references/training-parameters/)。实际版本1.2.8。
- [scikit-learn LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)。实际版本1.7.0。

GitHub权重与CART源码经gh-proxy.com下载；CatBoost经阿里云PyPI镜像安装。无临床数据上传。
