#!/usr/bin/env python3
"""TE 2.12 的 FlashAttention 门卫白名单没把 sm_103(B300) 算进 '100+'，
head_dim>192 时误禁 flash，导致回退 unfused 在 64K 序列上 OOM。
kernel 本体已实测通过(fwd+bwd+varlen, hd=256)，此处仅把 (10,3) 加进白名单。幂等。"""
import transformer_engine, os, re

f = os.path.join(os.path.dirname(transformer_engine.__file__),
                 "pytorch", "attention", "dot_product_attention", "utils.py")
src = open(f).read()
OLD = "device_compute_capability not in ((8, 0), (9, 0), (10, 0), (12, 0))"
NEW = "device_compute_capability not in ((8, 0), (9, 0), (10, 0), (10, 3), (12, 0))"
if NEW in src:
    print("[patch_te_sm103] 已打过，跳过")
elif OLD in src:
    src = src.replace(OLD, NEW, 1)
    open(f, "w").write(src)
    print("[patch_te_sm103] 已加 (10,3) 进 FlashAttention head_dim>192 白名单:", f)
else:
    raise SystemExit("[patch_te_sm103] 未找到目标行，TE 版本可能变了: " + f)
