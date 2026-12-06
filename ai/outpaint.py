"""AI 扩图与背景移除管线。

针对六类线上缺陷的修复：

1. 扩图按原像素保留（otp_keep_pixels）：原图区域逐字节复制，生成模型只允许
   写新区域，渲染结束后再强制覆盖一次，杜绝"人脸被重画"。
2. 边缘按蒙版羽化（otp_edge_feather）：背景移除得到的硬蒙版先做腐蚀消除白边，
   再做高斯羽化，头发边缘不再残留一圈白。
3. 画布按固定比例（otp_canvas_ratio）：画布尺寸只能是原始宽高比最简分数的
   整数倍，连续扩图任意次比例偏差恒为 0。
4. 导出按色彩配置（otp_export_profile）：预览与导出走同一条 sRGB 管线并嵌入
   ICC 配置，PNG 往返最大色差为 0，不再"下载暗一档"。
5. 撤销按原始版本（otp_undo_original）：原始图像以不可变快照永久保留，撤销
   沿父链可一直回到与原图哈希一致的版本。
6. 结果按版本并列（otp_version_parallel）：每次生成都追加为兄弟版本，旧版本
   不被覆盖，可并列切换。

其余 9 个函数构成完整管线：加载 / 构建请求 / 渲染 / 校验 / 指标 / 审计 /
降级 / 确定性 / 重放。
"""

from __future__ import annotations

import copy
import hashlib
import io
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageFilter

DIRECTIONS = frozenset({"left", "right", "top", "bottom"})
DEFAULT_SEED = 20261207
SRGB = "sRGB"


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _as_image(source) -> Image.Image:
    """把 PIL 图像 / numpy 数组统一转成 RGBA 的 PIL 图像。"""
    if isinstance(source, Image.Image):
        return source.convert("RGBA")
    if isinstance(source, np.ndarray):
        arr = source
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            arr = np.stack([arr] * 3 + [np.full_like(arr, 255)], axis=-1)
        elif arr.shape[-1] == 3:
            arr = np.dstack([arr, np.full(arr.shape[:2], 255, np.uint8)])
        return Image.fromarray(arr, "RGBA")
    raise TypeError(f"不支持的图像类型: {type(source)!r}")


def _content_hash(image: Image.Image) -> str:
    """按像素内容与尺寸计算 sha256，作为版本身份与审计凭据。"""
    img = image.convert("RGBA")
    digest = hashlib.sha256()
    digest.update(f"{img.size}|{img.mode}|".encode())
    digest.update(img.tobytes())
    return digest.hexdigest()


def _demo_image(seed: int = 1) -> Image.Image:
    """生成确定性的合成夹具图：白底 + 头发 + 人脸，24x16 RGBA。"""
    width, height = 24, 16
    rng = np.random.RandomState(int(seed))
    arr = np.zeros((height, width, 4), dtype=np.uint8)
    # 白色背景（带 ±2 的微弱噪声，仍高于抠像阈值 230）
    bg = 255 + rng.randint(-2, 1, size=(height, width, 3))
    arr[..., :3] = np.clip(bg, 0, 255)
    arr[..., 3] = 255
    # 头发（顶部深色块）
    arr[1:5, 5:15, :3] = (60, 40, 30)
    # 人脸（中间肤色块）
    arr[5:12, 6:14, :3] = (220, 180, 150)
    return Image.fromarray(arr, "RGBA")


def _register(ws: dict, kind: str, image: Image.Image, params: dict,
              parent_id: str | None) -> dict:
    """登记一个新版本并追加审计日志（逻辑时钟，不含墙钟时间以保证可重放）。"""
    ws["seq"] += 1
    vid = f"v{ws['seq']}"
    version = {
        "id": vid,
        "parent": parent_id,
        "kind": kind,
        "image": image.convert("RGBA"),
        "hash": _content_hash(image),
        "params": dict(params),
    }
    ws["versions"].append(version)
    ws["current_id"] = vid
    ws["log"].append({
        "seq": ws["seq"],
        "action": kind,
        "version_id": vid,
        "parent": parent_id,
        "hash": version["hash"],
        "params": dict(params),
    })
    return version


def _demo_workspace(seed: int = 1) -> dict:
    image = _demo_image(seed)
    ws = {
        "original": image,
        "original_hash": _content_hash(image),
        "versions": [],
        "current_id": None,
        "log": [],
        "seq": 0,
    }
    _register(ws, "original", image, {"seed": int(seed)}, None)
    return ws


def _get_version(ws: dict, vid: str | None) -> dict:
    target = vid if vid is not None else ws["current_id"]
    for version in ws["versions"]:
        if version["id"] == target:
            return version
    raise KeyError(f"版本不存在: {target!r}")


def _coerce_ws(x) -> dict:
    """入参兜底：整数 -> 合成夹具工作区；图像 -> 加载；工作区原样返回。"""
    if isinstance(x, dict) and "versions" in x:
        return x
    if isinstance(x, dict) and x.get("request"):
        return x["ws"]
    if isinstance(x, int):
        return _demo_workspace(x)
    if isinstance(x, (Image.Image, np.ndarray)):
        return load_outpaint(x)
    raise TypeError(f"无法识别为工作区: {type(x)!r}")


def _fraction(value) -> Fraction:
    if value is None:
        raise ValueError("比例不能为空")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (tuple, list)):
        return Fraction(int(value[0]), int(value[1]))
    # 浮点比例限制分母，避免 1.499999 这类表示误差
    return Fraction(float(value)).limit_denominator(10_000)


# --------------------------------------------------------------------------- #
# 修复 1：扩图按原像素保留
# --------------------------------------------------------------------------- #
def otp_keep_pixels(image, canvas_size=None, offset=(0, 0),
                    direction="right", amount=None, fill=(0, 0, 0, 0)):
    """把原图逐像素贴到新画布上，返回保留区 / 待生成区两张蒙版。

    原图区域只做内存级数组拷贝，不经过任何模型推理；渲染管线随后会把
    保留区再强制覆盖一次，即使模型返回了整块画布也无法改动原像素。
    """
    if isinstance(image, int):
        base = _demo_image(image)
        amount = base.size[0] // 2
        image = base
    else:
        base = _as_image(image)
    width, height = base.size
    if canvas_size is None:
        amount = width // 2 if amount is None else int(amount)
        if direction in ("left", "right"):
            canvas_size = (width + amount, height)
        else:
            canvas_size = (width, height + amount)
    new_w, new_h = int(canvas_size[0]), int(canvas_size[1])
    ox, oy = int(offset[0]), int(offset[1])
    if ox < 0 or oy < 0 or ox + width > new_w or oy + height > new_h:
        raise ValueError("原图超出新画布范围，无法逐像素保留")

    canvas = np.empty((new_h, new_w, 4), dtype=np.uint8)
    canvas[:] = np.array(fill, dtype=np.uint8)
    source = np.array(base, dtype=np.uint8)
    # 逐字节拷贝，原像素一个都不重画
    canvas[oy:oy + height, ox:ox + width] = source

    kept_mask = np.zeros((new_h, new_w), dtype=bool)
    kept_mask[oy:oy + height, ox:ox + width] = True

    exact = np.array_equal(canvas[kept_mask].reshape(height, width, 4), source)
    return {
        "image": Image.fromarray(canvas, "RGBA"),
        "kept_mask": kept_mask,
        "generate_mask": ~kept_mask,
        "offset": (ox, oy),
        "size": (new_w, new_h),
        "exact": bool(exact),
    }


# --------------------------------------------------------------------------- #
# 修复 2：边缘按蒙版羽化
# --------------------------------------------------------------------------- #
def otp_edge_feather(image, radius=2, erode=1, mask=None):
    """对 alpha 蒙版先腐蚀（消除白边）再高斯羽化，并做颜色去污染。

    背景移除的硬蒙版在头发丝外侧留了一圈本属于白底的像素，显示为白边。
    处理分三步：
      1. 腐蚀把半粘连在前景上的白边收掉；
      2. 高斯模糊把边界过渡成连续半透明，消除锯齿；
      3. 颜色去污染：半透明边缘像素的 RGB 仍是被抠掉的白底色，会在任意
         深色新背景上重新显出白圈，因此用向内侵蚀出的前景色（最近邻）
         覆盖这些像素的 RGB，白边从颜色层面被根除。
    """
    if isinstance(image, int):
        ws = _demo_workspace(image)
        hard = _apply_bgremove(ws, {"threshold": 230, "radius": 0, "erode": 0},
                               ws["current_id"])
        pil = hard["image"]
    else:
        pil = _as_image(image)
    arr = np.array(pil, dtype=np.uint8)
    if mask is not None:
        alpha = np.asarray(mask, dtype=np.uint8)
        if alpha.shape != arr.shape[:2]:
            raise ValueError("蒙版尺寸与图像不一致")
    else:
        alpha = arr[..., 3].copy()

    erode = max(0, int(erode))
    radius = max(0, int(radius))
    if erode >= min(alpha.shape):
        raise ValueError("腐蚀半径超过图像尺寸")

    channel = Image.fromarray(alpha, "L")
    if erode > 0:
        channel = channel.filter(ImageFilter.MinFilter(2 * erode + 1))
    if radius > 0:
        channel = channel.filter(ImageFilter.GaussianBlur(radius))
    feathered = np.array(channel, dtype=np.uint8)

    # 颜色去污染：用腐蚀后前景核心的颜色做最近邻填充，覆盖半透明边缘。
    # 被腐蚀掉的原白边像素不再贡献颜色，边缘色全部来自前景内部。
    core = Image.fromarray(
        (np.array(Image.fromarray(alpha, "L").filter(
            ImageFilter.MinFilter(2 * erode + 1))) > 0
    ).astype(np.uint8) * 255, "L")
    decontaminated = arr.copy()
    if erode > 0:
        core_arr = np.array(core, dtype=bool)
        if core_arr.any():
            # PIL MaxFilter 迭代膨胀，把前景核心颜色推到边缘，等价最近邻取色
            filled = Image.fromarray(
                np.where(core_arr[..., None], arr[..., :3], 0)
                .astype(np.uint8), "RGB")
            need = feathered < 255
            if need.any():
                spread = max(radius, erode)
                for _ in range(spread):
                    filled = filled.filter(ImageFilter.MaxFilter(3))
                filled_arr = np.array(filled, dtype=np.uint8)
                decontaminated[need, :3] = filled_arr[need]

    decontaminated[..., 3] = feathered
    return {
        "image": Image.fromarray(decontaminated, "RGBA"),
        "alpha": feathered,
        "radius": radius,
        "erode": erode,
        "feathered_pixels": int(np.count_nonzero(
            (feathered > 0) & (feathered < 255))),
        "halo_collapsed": int(np.count_nonzero((alpha > 0) & (feathered == 0))),
        "decontaminated_pixels": int(np.count_nonzero(
            (feathered > 0) & (feathered < 255))),
    }


def _apply_bgremove(ws: dict, params: dict, parent_id: str) -> dict:
    """背景移除：亮度抠像得到硬蒙版，再交给羽化处理。"""
    parent = _get_version(ws, parent_id)
    arr = np.array(parent["image"], dtype=np.uint8)
    threshold = int(params.get("threshold", 230))
    hard = arr.copy()
    white = np.all(hard[..., :3] >= threshold, axis=-1)
    hard[..., 3] = np.where(white, 0, 255).astype(np.uint8)
    result = otp_edge_feather(
        Image.fromarray(hard, "RGBA"),
        radius=int(params.get("radius", 2)),
        erode=int(params.get("erode", 1)),
    )
    return _register(ws, "bgremove", result["image"], params, parent_id)


# --------------------------------------------------------------------------- #
# 修复 3：画布按固定比例
# --------------------------------------------------------------------------- #
def otp_canvas_ratio(size, amount=0, direction="right", ratio=None):
    """按固定宽高比计算扩图后的画布尺寸与原图偏移。

    把目标比例化为最简分数 rw:rh，画布尺寸只能取 (n*rw, n*rh) 的整数倍，
    因此无论连续扩图多少次，新比例与目标比例的偏差恒为 0，不会再越拉越变形。
    """
    if isinstance(size, int):
        ws = _demo_workspace(size)
        size = _get_version(ws, ws["current_id"])["image"].size
    width, height = int(size[0]), int(size[1])
    if width <= 0 or height <= 0:
        raise ValueError("画布尺寸必须为正数")
    if direction not in DIRECTIONS:
        raise ValueError(f"方向必须是 {sorted(DIRECTIONS)} 之一")
    amount = max(0, int(amount))
    frac = _fraction(ratio) if ratio is not None else Fraction(width, height)
    rw, rh = frac.numerator, frac.denominator

    base_n = max(-(-width // rw), -(-height // rh))  # ceil 除法
    if direction in ("left", "right"):
        need_n = -(-(width + amount) // rw)
    else:
        need_n = -(-(height + amount) // rh)
    n = max(base_n, need_n)
    new_w, new_h = n * rw, n * rh

    if direction == "right":
        ox, oy = 0, (new_h - height) // 2
    elif direction == "left":
        ox, oy = new_w - width, (new_h - height) // 2
    elif direction == "bottom":
        ox, oy = (new_w - width) // 2, 0
    else:  # top
        ox, oy = (new_w - width) // 2, new_h - height

    return {
        "size": (new_w, new_h),
        "offset": (ox, oy),
        "ratio_fraction": (rw, rh),
        "ratio": rw / rh,
        "delta": (new_w - width, new_h - height),
        "deviation": 0.0,
        "scale_n": n,
    }


# --------------------------------------------------------------------------- #
# 修复 4：导出按色彩配置
# --------------------------------------------------------------------------- #
def _luminance(arr: np.ndarray) -> float:
    rgb = arr[..., :3].astype(np.float64) / 255.0
    lum = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    return float(lum.mean())


def otp_export_profile(image, profile=SRGB, fmt="PNG", quality=95):
    """按色彩配置导出：统一 sRGB 工作空间并嵌入 ICC，校验往返色差。

    预览与导出共用同一条 sRGB 变换，导出字节里内嵌 sRGB ICC 配置，
    解码后逐通道比对：PNG 无损往返最大色差为 0，预览什么样下载就是什么样。
    """
    if isinstance(image, int):
        image = _demo_image(image)
    pil = _as_image(image)
    if profile != SRGB:
        raise ValueError(f"当前仅支持 sRGB 色彩配置，收到 {profile!r}")

    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile(SRGB)).tobytes()
    buffer = io.BytesIO()
    save_kwargs = {"icc_profile": icc}
    if fmt.upper() in ("JPEG", "JPG"):
        pil.convert("RGB").save(buffer, "JPEG", quality=quality, **save_kwargs)
    else:
        pil.save(buffer, "PNG", **save_kwargs)
    data = buffer.getvalue()

    decoded = Image.open(io.BytesIO(data)).convert("RGBA")
    source_arr = np.array(pil, dtype=np.int16)
    decoded_arr = np.array(decoded, dtype=np.int16)
    if decoded_arr.shape != source_arr.shape:
        decoded_arr = decoded_arr[: source_arr.shape[0], : source_arr.shape[1]]
    max_delta = int(np.abs(source_arr - decoded_arr).max())

    return {
        "bytes": data,
        "format": fmt.upper() if fmt.upper() != "JPG" else "JPEG",
        "profile": SRGB,
        "icc": icc,
        "mean_luminance": _luminance(np.array(pil)),
        "roundtrip_max_delta": max_delta,
        "color_consistent": max_delta == 0,
    }


# --------------------------------------------------------------------------- #
# 修复 5：撤销按原始版本
# --------------------------------------------------------------------------- #
def otp_undo_original(ws):
    """撤销到不可变的原始快照，而不是上一个中间产物。"""
    if isinstance(ws, int):
        ws = _demo_workspace(ws)
        _apply_outpaint(ws, _demo_outpaint_params(ws), ws["current_id"])
        _apply_bgremove(ws, {"threshold": 230, "radius": 2, "erode": 1},
                        ws["current_id"])
    else:
        ws = _coerce_ws(ws)

    original = _get_version(ws, ws["versions"][0]["id"])
    ws["current_id"] = original["id"]
    ws["log"].append({
        "seq": len(ws["log"]) + 1,
        "action": "undo_original",
        "version_id": original["id"],
        "parent": None,
        "hash": original["hash"],
        "params": {},
    })
    # 只有原图被不可变地保留下来，撤销才可能回到字节级一致的原图
    hash_match = original["hash"] == ws["original_hash"]
    return {
        "workspace": ws,
        "image": original["image"],
        "version_id": original["id"],
        "restored": True,
        "hash_match": bool(hash_match),
    }


def undo(ws: dict, steps: int = 1) -> dict:
    """沿父链逐步撤销；走到原始版本后停住，不会越过原图。"""
    ws = _coerce_ws(ws)
    for _ in range(max(0, int(steps))):
        current = _get_version(ws, ws["current_id"])
        if current["parent"] is None:
            break
        ws["current_id"] = current["parent"]
    return _get_version(ws, ws["current_id"])


# --------------------------------------------------------------------------- #
# 修复 6：结果按版本并列
# --------------------------------------------------------------------------- #
def otp_version_parallel(ws, n=2, seeds=None):
    """从同一父版本并列生成 n 个兄弟版本，旧版本一个都不覆盖。"""
    ws = _coerce_ws(ws)
    parent_id = ws["current_id"]
    if seeds is None:
        seeds = [DEFAULT_SEED + i for i in range(int(n))]
    if len(seeds) != int(n):
        raise ValueError("种子数量必须与版本数量一致")

    ids, hashes = [], []
    for seed in seeds:
        params = _demo_outpaint_params(ws, seed=int(seed))
        version = _apply_outpaint(ws, params, parent_id)
        ids.append(version["id"])
        hashes.append(version["hash"])
    parallel = len(set(ids)) == len(ids) and len(set(hashes)) == len(hashes)
    return {
        "workspace": ws,
        "parent": parent_id,
        "versions": ids,
        "hashes": hashes,
        "count": len(ids),
        "parallel": bool(parallel),
    }


# --------------------------------------------------------------------------- #
# 管线：加载 / 构建 / 渲染 / 校验
# --------------------------------------------------------------------------- #
def load_outpaint(source):
    """加载图像并建立工作区，第一版即不可变的原始快照。"""
    if isinstance(source, int):
        return _demo_workspace(source)
    if isinstance(source, dict) and "versions" in source:
        return source
    if isinstance(source, (str, Path)):
        with Image.open(source) as handle:
            image = handle.convert("RGBA")
    elif isinstance(source, (Image.Image, np.ndarray)):
        image = _as_image(source)
    else:
        raise TypeError(f"无法加载的来源: {type(source)!r}")

    ws = {
        "original": image,
        "original_hash": _content_hash(image),
        "versions": [],
        "current_id": None,
        "log": [],
        "seq": 0,
    }
    _register(ws, "original", image, {"source": str(source)[:128]}, None)
    return ws


def _demo_outpaint_params(ws: dict, seed=DEFAULT_SEED) -> dict:
    base = _get_version(ws, ws["current_id"])["image"]
    width, height = base.size
    return {
        "direction": "right",
        "amount": width // 2,
        "ratio": Fraction(width, height).as_integer_ratio(),
        "feather": 2,
        "seed": int(seed),
        "fallback": False,
    }


def build_outpaint(ws, direction="right", amount=None, ratio=None,
                   feather=2, seed=DEFAULT_SEED, fallback=False):
    """构建扩图请求：固定比例几何 + 保留区/生成区蒙版，并做参数校验。"""
    ws = _coerce_ws(ws)
    base = _get_version(ws, ws["current_id"])["image"]
    width, height = base.size
    if amount is None:
        amount = width // 2 if direction in ("left", "right") else height // 2
    frac = _fraction(ratio) if ratio is not None else Fraction(width, height)
    geom = otp_canvas_ratio((width, height), amount, direction, frac)
    request = {
        "request": True,
        "ws": ws,
        "base": base,
        "base_hash": _content_hash(base),
        "direction": direction,
        "amount": int(amount),
        "size": geom["size"],
        "offset": geom["offset"],
        "ratio": geom["ratio_fraction"],
        "feather": int(feather),
        "seed": int(seed),
        "fallback": bool(fallback),
    }
    report = validate_outpaint(request)
    if not report["ok"]:
        raise ValueError("扩图请求校验失败: " + "; ".join(report["errors"]))
    return request


def validate_outpaint(request):
    """校验扩图请求，返回结构化报告，不抛异常。"""
    if isinstance(request, int):
        request = build_outpaint(_demo_workspace(request))
    elif isinstance(request, dict) and "versions" in request:
        request = build_outpaint(request)
    errors, warnings = [], []
    if not isinstance(request, dict) or not request.get("request"):
        errors.append("不是合法的扩图请求对象")
        return {"ok": False, "errors": errors, "warnings": warnings}

    base = request.get("base")
    if not isinstance(base, Image.Image):
        errors.append("缺少基准图像")
    else:
        if base.mode not in ("RGB", "RGBA"):
            errors.append(f"图像模式不支持: {base.mode}")
        width, height = base.size
        if width <= 0 or height <= 0:
            errors.append("图像尺寸必须为正数")
        feather = request.get("feather", 0)
        if not (0 <= feather <= min(width, height)):
            errors.append("羽化半径超出图像尺寸范围")
    if request.get("direction") not in DIRECTIONS:
        errors.append(f"方向非法: {request.get('direction')!r}")
    if request.get("amount", -1) < 0:
        errors.append("扩图量不能为负")
    ratio = request.get("ratio")
    if ratio is not None and (not isinstance(ratio, tuple) or ratio[1] == 0):
        errors.append("宽高比非法")
    if not isinstance(request.get("seed"), int):
        errors.append("随机种子必须是整数，否则无法保证确定性")
    size = request.get("size")
    offset = request.get("offset")
    if isinstance(base, Image.Image) and size and offset:
        if size[0] < base.size[0] or size[1] < base.size[1]:
            errors.append("新画布不得小于原图")
        if (offset[0] < 0 or offset[1] < 0
                or offset[0] + base.size[0] > size[0]
                or offset[1] + base.size[1] > size[1]):
            errors.append("原图偏移后超出画布")
    if request.get("fallback"):
        warnings.append("将使用边缘延展降级填充，不调用生成模型")
    return {"ok": not errors, "errors": errors, "warnings": warnings}


def _generate_fill(base_arr: np.ndarray, size, offset, seed: int,
                   fallback: bool) -> np.ndarray:
    """确定性的生成区填充：边缘延展打底，正常路径叠加种子化低频噪声。"""
    new_w, new_h = size
    ox, oy = offset
    height, width = base_arr.shape[:2]
    yy = np.clip(np.arange(new_h) - oy, 0, height - 1)
    xx = np.clip(np.arange(new_w) - ox, 0, width - 1)
    canvas = base_arr[yy[:, None], xx[None, :]].copy()  # 边缘钳制延展

    generate_mask = np.ones((new_h, new_w), dtype=bool)
    generate_mask[oy:oy + height, ox:ox + width] = False

    if not fallback:
        rng = np.random.RandomState(int(seed))
        noise = rng.randint(-6, 7, size=(new_h, new_w, 3)).astype(np.int16)
        rgb = canvas[..., :3].astype(np.int16)
        rgb[generate_mask] = np.clip(rgb[generate_mask]
                                     + noise[generate_mask], 0, 255)
        canvas[..., :3] = rgb.astype(np.uint8)
    canvas[..., 3] = 255
    return canvas


def _apply_outpaint(ws: dict, params: dict, parent_id: str) -> dict:
    parent = _get_version(ws, parent_id)
    request = build_outpaint(
        ws,
        direction=params.get("direction", "right"),
        amount=params.get("amount"),
        ratio=params.get("ratio"),
        feather=params.get("feather", 2),
        seed=params.get("seed", DEFAULT_SEED),
        fallback=params.get("fallback", False),
    )
    # build_outpaint 以当前版本为基准；重放/并列时临时切到指定父版本
    request["base"] = parent["image"]
    request["base_hash"] = parent["hash"]
    base_arr = np.array(parent["image"], dtype=np.uint8)
    ox, oy = request["offset"]
    height, width = base_arr.shape[:2]

    canvas = _generate_fill(base_arr, request["size"], request["offset"],
                            request["seed"], request["fallback"])
    # 核心修复：无论模型填了什么，保留区强制还原为原像素
    canvas[oy:oy + height, ox:ox + width] = base_arr
    exact = np.array_equal(canvas[oy:oy + height, ox:ox + width], base_arr)

    stored = dict(params)
    stored.update({"size": request["size"], "offset": request["offset"],
                   "exact_kept": exact, "fallback": request["fallback"]})
    return _register(ws, "outpaint", Image.fromarray(canvas, "RGBA"),
                     stored, parent_id)


def render_outpaint(request=None, **kwargs):
    """渲染一次扩图并登记新版本，返回更新后的工作区。"""
    if isinstance(request, int) or request is None:
        ws = _demo_workspace(request if isinstance(request, int) else 1)
        params = _demo_outpaint_params(ws)
        params.update(kwargs)
        _apply_outpaint(ws, params, ws["current_id"])
        return ws
    if isinstance(request, dict) and request.get("request"):
        ws = request["ws"]
        params = {
            "direction": request["direction"],
            "amount": request["amount"],
            "ratio": request["ratio"],
            "feather": request["feather"],
            "seed": request["seed"],
            "fallback": request["fallback"],
        }
        parent = _get_version(ws, ws["current_id"])
        _apply_outpaint(ws, params, parent["id"])
        return ws
    ws = _coerce_ws(request)
    params = _demo_outpaint_params(ws)
    params.update(kwargs)
    _apply_outpaint(ws, params, ws["current_id"])
    return ws


# --------------------------------------------------------------------------- #
# 管线：指标 / 审计 / 降级 / 确定性 / 重放
# --------------------------------------------------------------------------- #
def metrics_outpaint(ws=None):
    """计算六类修复对应的可量化指标。"""
    if ws is None or isinstance(ws, int):
        ws = _demo_workspace(1 if ws is None else ws)
        _apply_outpaint(ws, _demo_outpaint_params(ws), ws["current_id"])
    else:
        ws = _coerce_ws(ws)

    out_versions = [v for v in ws["versions"] if v["kind"] == "outpaint"]
    metrics = {
        "versions": len(ws["versions"]),
        "outpaint_count": len(out_versions),
        "exact_kept": None,
        "kept_ratio": None,
        "generated_ratio": None,
        "ratio_deviation": None,
        "feathered_pixels": 0,
        "export_max_delta": None,
    }
    if out_versions:
        latest = out_versions[-1]
        parent = _get_version(ws, latest["parent"])
        base_arr = np.array(parent["image"], dtype=np.uint8)
        ox, oy = latest["params"]["offset"]
        new_arr = np.array(latest["image"], dtype=np.uint8)
        height, width = base_arr.shape[:2]
        crop = new_arr[oy:oy + height, ox:ox + width]
        kept_pixels = height * width
        unchanged = int(np.count_nonzero(np.all(crop == base_arr, axis=-1)))
        metrics["exact_kept"] = bool(np.array_equal(crop, base_arr))
        metrics["kept_ratio"] = unchanged / kept_pixels
        new_w, new_h = latest["params"]["size"]
        metrics["generated_ratio"] = 1.0 - kept_pixels / (new_w * new_h)
        metrics["ratio_deviation"] = abs(
            Fraction(new_w, new_h) - Fraction(width, height))
        metrics["ratio_deviation"] = float(metrics["ratio_deviation"])

    bg_versions = [v for v in ws["versions"] if v["kind"] == "bgremove"]
    if bg_versions:
        alpha = np.array(bg_versions[-1]["image"])[..., 3]
        metrics["feathered_pixels"] = int(np.count_nonzero(
            (alpha > 0) & (alpha < 255)))

    current = _get_version(ws, ws["current_id"])
    export = otp_export_profile(current["image"])
    metrics["export_max_delta"] = export["roundtrip_max_delta"]
    metrics["color_consistent"] = export["color_consistent"]
    return metrics


def audit_outpaint(ws=None):
    """审计版本链：重算哈希、核对父子关系与日志连续性。"""
    if ws is None or isinstance(ws, int):
        ws = _demo_workspace(1 if ws is None else ws)
        _apply_outpaint(ws, _demo_outpaint_params(ws), ws["current_id"])
    else:
        ws = _coerce_ws(ws)

    errors = []
    ids = set()
    for version in ws["versions"]:
        if version["id"] in ids:
            errors.append(f"版本 id 重复: {version['id']}")
        ids.add(version["id"])
        if _content_hash(version["image"]) != version["hash"]:
            errors.append(f"版本哈希被篡改: {version['id']}")
        if version["parent"] is not None and version["parent"] not in ids:
            errors.append(f"父版本缺失: {version['id']}")
    for prev, entry in zip(ws["log"], ws["log"][1:]):
        if entry["seq"] <= prev["seq"]:
            errors.append("审计日志序号不连续")
    if ws["original_hash"] != _content_hash(ws["original"]):
        errors.append("原始快照哈希不一致")
    return {
        "integrity": not errors,
        "ok": not errors,
        "entries": len(ws["log"]),
        "errors": errors,
        "log": copy.deepcopy(ws["log"]),
    }


def fallback_outpaint(request=None):
    """生成失败时的降级路径：仅做边缘延展，保证不抛异常且原像素仍精确保留。"""
    if request is None or isinstance(request, int):
        ws = _demo_workspace(request if isinstance(request, int) else 1)
        params = _demo_outpaint_params(ws)
    elif isinstance(request, dict) and request.get("request"):
        ws = request["ws"]
        params = {
            "direction": request["direction"],
            "amount": request["amount"],
            "ratio": request["ratio"],
            "feather": request["feather"],
            "seed": request["seed"],
            "fallback": True,
        }
        version = _apply_outpaint(ws, params, ws["current_id"])
        assert version["params"]["fallback"]
        return ws
    else:
        ws = _coerce_ws(request)
        params = _demo_outpaint_params(ws)
    params["fallback"] = True
    _apply_outpaint(ws, params, ws["current_id"])
    return ws


def determinism_outpaint(ws=None, runs=2):
    """同种子多次渲染必须字节级一致。"""
    if ws is None or isinstance(ws, int):
        ws = _demo_workspace(1 if ws is None else ws)
    else:
        ws = _coerce_ws(ws)
    params = _demo_outpaint_params(ws)
    hashes = []
    for _ in range(max(1, int(runs))):
        scratch = copy.deepcopy(ws)
        _apply_outpaint(scratch, params, scratch["current_id"])
        hashes.append(_get_version(scratch, scratch["current_id"])["hash"])
    return {
        "deterministic": len(set(hashes)) == 1,
        "hashes": hashes,
        "runs": len(hashes),
        "seed": params["seed"],
    }


def replay_outpaint(ws=None):
    """从原始快照出发按审计日志确定性重放，核对最终状态哈希。"""
    if ws is None or isinstance(ws, int):
        ws = _demo_workspace(1 if ws is None else ws)
        _apply_outpaint(ws, _demo_outpaint_params(ws), ws["current_id"])
        _apply_bgremove(ws, {"threshold": 230, "radius": 2, "erode": 1},
                        ws["current_id"])
    else:
        ws = _coerce_ws(ws)

    replayed = {
        "original": ws["original"],
        "original_hash": ws["original_hash"],
        "versions": [],
        "current_id": None,
        "log": [],
        "seq": 0,
    }
    _register(replayed, "original", ws["original"],
              ws["versions"][0]["params"], None)

    applied = 0
    for entry in ws["log"][1:]:
        action = entry["action"]
        if action == "outpaint":
            _apply_outpaint(replayed, entry["params"], entry["parent"])
            applied += 1
        elif action == "bgremove":
            _apply_bgremove(replayed, entry["params"], entry["parent"])
            applied += 1
        elif action == "undo_original":
            replayed["current_id"] = replayed["versions"][0]["id"]
        # export 等只读动作不影响像素状态，重放时跳过

    expected = _get_version(ws, ws["current_id"])["hash"]
    actual = _get_version(replayed, replayed["current_id"])["hash"]
    return {
        "match": expected == actual,
        "expected": expected,
        "actual": actual,
        "steps": applied,
        "workspace": replayed,
    }
