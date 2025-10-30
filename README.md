房价二分类挑战 — 参赛者仓库

文件说明：
- data/train.csv : 训练集（含标签 AboveMedianPrice）
- data/test_features.csv : 测试集特征（无标签）
- baseline/train_baseline.py : 示例基线模型（Keras 二分类 MLP）
- submission_format.csv : 提交格式示例

任务：
- 预测 test_features.csv 中每个 id 对应的 AboveMedianPrice（0 或 1）
- 提交文件：CSV，列名为 id,AboveMedianPrice

运行 baseline（示例）：
1. 安装依赖：pip install -r requirements.txt
2. 训练并生成 submission：python baseline/train_baseline.py --data-dir data --output submission.csv
3. 将 submission.csv 提交给赛事系统或组织者
