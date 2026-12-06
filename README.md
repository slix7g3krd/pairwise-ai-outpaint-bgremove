# pairwise-ai-outpaint-bgremove

## 领域

应用开发

## 主题

AI 扩图与背景移除

## 说明

扩图按原像素、边缘按羽化、画布按比例、导出按色彩配置、撤销按原版、结果按版本并列。

## 六个线上缺陷与修复

| # | 用户现象 | 修复函数 | 实现保证 |
|---|---|---|---|
| 1 | 向右扩图后左侧原内容被重画、人脸变了 | `otp_keep_pixels` | 原图区域逐字节数组拷贝；渲染结束后保留区再强制覆盖一次，生成模型只能写生成区，`exact_kept=True` |
| 2 | 背景移除后头发边缘残留一圈白边 | `otp_edge_feather` | 硬蒙版先腐蚀收掉白边、再高斯羽化，并做颜色去污染：半透明边缘 RGB 用前景核心色填充，不再带被抠掉的白色 |
| 3 | 连续扩图三次画布比例失真 | `otp_canvas_ratio` | 画布尺寸只能取原始宽高比最简分数的整数倍 `(n*rw, n*rh)`，任意次扩图比例偏差恒为 0 |
| 4 | 下载结果比预览暗一档 | `otp_export_profile` | 预览与导出共用 sRGB 管线并嵌入 ICC；PNG 往返最大色差 0，JPEG 无伽马偏移 |
| 5 | 撤销背景移除回到扩图版，原图找不回 | `otp_undo_original` | 原始图像作为不可变快照永久保留（v1），撤销直达与原图哈希一致的版本；`undo` 支持沿父链逐步回退 |
| 6 | 多次扩图结果互相覆盖 | `otp_version_parallel` | 每次生成追加为兄弟版本，共享同一父版本、id 与哈希互不相同，历史版本全部保留可并列切换 |

## 目录

- `ai/__init__.py`
- `ai/outpaint.py`：6 个修复入口 + 9 个管线函数（加载 / 构建 / 渲染 / 校验 / 指标 / 审计 / 降级 / 确定性 / 重放）
- `tests/test_outpaint.py`：15 个参数化契约用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 管线函数

- `load_outpaint`：加载 PIL / numpy / 文件，建立带不可变原始快照的工作区
- `build_outpaint` / `validate_outpaint`：构建并校验扩图请求（尺寸、方向、比例、种子）
- `render_outpaint`：确定性渲染（边缘延展 + 种子化生成区填充），原像素强制保留
- `metrics_outpaint`：量化六类修复（保留率、比例偏差、羽化像素数、导出色差）
- `audit_outpaint`：版本哈希链与审计日志完整性校验，可检出像素篡改
- `fallback_outpaint`：生成失败时降级为纯边缘延展，不抛异常且原像素仍精确保留
- `determinism_outpaint`：同种子多次渲染字节级一致
- `replay_outpaint`：从原始快照按审计日志确定性重放，最终状态哈希一致

## 运行

```bash
python -m pytest -q
```

当前状态：15 个用例全部通过。
