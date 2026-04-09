# Chest X-Ray Classification

这个目录现在只保留了项目主干：

- `src/`：数据集与 MAE 分类模型
- `scripts/pretrain_mae_ssl.py`：MAE 自监督预训练
- `scripts/finetune_mae.py`：分类微调
- `scripts/evaluate_mae.py`：模型评估
- `scripts/run_mae_ssl_then_finetune.py`：一键串联预训练和微调

仓库不包含数据文件。运行前请在本地准备：

- `data/finish/control`
- `data/finish/pphn`

默认数据路径就是 `data/finish`，数据放到上述目录后即可直接运行。

安装依赖：

```bash
pip install -r requirements.txt
```

两阶段训练：

```bash
python scripts/run_mae_ssl_then_finetune.py
```

只做微调：

```bash
python scripts/finetune_mae.py
```

评估模型：

```bash
python scripts/evaluate_mae.py --checkpoint checkpoints/<exp>/best_model.pth
```
