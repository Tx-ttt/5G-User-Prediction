# 5G 用户预测

## 问题背景
- 在 2022 世界互联网大会乌镇峰会期间发布的《世界互联网发展报告 2022》显示，2022 年第一季度，全球 5G 用户数增加 7000 万人，总数达到 6.2 亿人左右，5G 人口覆盖率超 25%。据爱立信及全球移动通信系统协会(GSMA)预测，到 2022 年底，全球 5G 用户数量将突破 10 亿人。
- 对于通信运营商来说，面对如此庞大的 5G 市场，如何基于一些用户侧的信息进行用户画像，再进一步对于潜在的 5G 使用者进行精准的推销十分有益。

## 🎯 项目目标
- 根据用户基本信息和通信相关数据、比如用户话费信息、流量、活跃行为、套餐
  类型、区域信息等特征字段，，然后通过训练数据训练模型，预测测试集中每个样本是否属于 5G 用
  户。
- 预测用户是否为 5G 用户（target = 1 表示是 5G 用户，target = 0 表示不是）

##  数据集说明
- 数据规模：800,000 条样本，60 个特征字段
- 特征字段：
  - 离散型特征（cat_0 ~ cat_19）：共 20 个
  - 数值型特征（num_0 ~ num_37）：共 38 个
- 目标字段：`target`（1 表示 5G 用户，0 表示非 5G 用户）
- 数据分布：非 5G 用户约 789,400 条，5G 用户约 10,600 条（类别不平衡）
- 缺失值：无缺失值

## 🔍 数据探索（EDA）
- ✅ 离散型特征分布分析（cat_0 ~ cat_19）
- ✅ 数值型特征 KDE 分布对比（num_0 ~ num_37）
- ✅ 相关性热力图
- 📁 EDA 图表保存在 `figures/` 文件夹

## 🛠️ 技术栈
- Python 3.10
- Pandas, NumPy（数据处理）
- Scikit-learn（机器学习）
- LightGBM, Random Forest, Logistic Regression（模型）
- SHAP（模型解释）
- Optuna（超参数调优）
- Matplotlib, Seaborn（可视化）


##  环境配置
### 方法 1：使用 conda（推荐）
```bash
conda env create -f environment.yml
conda activate 5g-uid
```

### 方法 2：使用 pip
```bash
pip install -r requirements.txt
```


## 👥 小组成员与分工
- 组长（成员1）：林思庭（EDA+特征工程+预处理+LGB+三模型对比+Notebook整合+代码审查+PPT汇报）
- 成员2：赵媛媛（随机森林建模+调参+输出对比数据）
- 成员3：张家颖（逻辑回归建模+调参+撰写实验报告(≤6页)）
- 成员4：童鑫（PPT制作+GitHub仓库+英文ReadMe+交叉验证与模型稳定性评估+SHAP可解释性分析+误差分析与阈值优化+推理脚本predict.py+GitHub Actions CI_）

## 📁 项目结构
```
5G-User-Prediction/
├── data/                          # 数据文件夹
│   ── train.csv                 # 训练数据
├── notebooks/                     # Jupyter Notebook 文件夹
│   ├── EDA.ipynb                 # 数据探索分析
│   ├── LightGBM_Model.ipynb      # LightGBM 模型
│   ├── Random_Forest_Model.ipynb # 随机森林模型
│   ── Logistic_Regression_Model.ipynb  # 逻辑回归模型
├── figures/                       # EDA 图表保存文件夹
├── src/                           # 工具函数
│   └── utils.py
├── environment.yml                # Conda 环境配置
├── requirements.txt               # Pip 依赖列表
└── README.md                      # 项目说明文档
```
