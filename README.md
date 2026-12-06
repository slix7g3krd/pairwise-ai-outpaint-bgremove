# pairwise-ai-outpaint-bgremove

## 领域

应用开发

## 主题

AI 扩图与背景移除

## 说明

扩图按原像素、边缘按羽化、撤销按原版。

## 目录

- `ai/__init__.py`
- `ai/outpaint.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_outpaint.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
