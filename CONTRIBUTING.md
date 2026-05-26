# 贡献指南（简版）

## 本地运行

```powershell
conda env create -f .\environment.yml
conda activate gamehelper
python .\tests\test_formula_reverse_minimal.py
```

## 如何新增一个模板

1. 在 `gamehelper/templates/` 下新增一个 `.py` 文件，实现模板类（参考现有 `linear.py`、`def_reduction.py`）。
2. 在 `gamehelper/templates/__init__.py` 导出模板（可选）。
3. 运行 `python .\tests\test_formula_reverse_minimal.py` 确保不破坏现有行为。

## 提交建议

- 保持改动尽量聚焦：一个 PR 做一件事
- 避免提交生成物：`__pycache__/`、`out_report.json` 等应被忽略

