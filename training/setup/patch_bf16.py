#!/usr/bin/env python3
"""把 pixel_values 在 encode 产出时就转成 bf16,减半后续 mp.Queue/collate/pickle/scatter 的数据量。
数值等价:模型侧 mm_gpts/utils.py 本来就 .type(visual.dtype) 转 bf16,中间无算术运算。
幂等:重复执行安全。用法: python patch_bf16.py [--revert]
"""
import sys, os, shutil, importlib.util

spec = importlib.util.find_spec('swift.dataset.packing')
if spec is None or not spec.origin:
    sys.exit('找不到 swift.dataset.packing,请确认在训练环境里执行')
F = spec.origin
BAK = F + '.bak_bf16'
MARK = '_cast_mm_bf16'

HELPER = '''

def _cast_mm_bf16(obj):
    """[PATCH] pixel_values fp32 -> bf16,减半传输量(模型侧本就转bf16,数值等价)"""
    import torch
    _KEYS = ('pixel_values', 'pixel_values_videos')

    def _c(d):
        if isinstance(d, dict):
            for k in _KEYS:
                v = d.get(k)
                if isinstance(v, torch.Tensor) and v.dtype == torch.float32:
                    d[k] = v.to(torch.bfloat16)
        return d

    if isinstance(obj, (list, tuple)):
        return [_c(x) for x in obj]
    return _c(obj)

'''

OLD = """                encoded_data = self.template.encode(data, return_length=True)
            except Exception as e:"""
NEW = """                encoded_data = self.template.encode(data, return_length=True)
                encoded_data = _cast_mm_bf16(encoded_data)  # [PATCH bf16]
            except Exception as e:"""

src = open(F).read()

if '--revert' in sys.argv:
    if os.path.exists(BAK):
        shutil.copy(BAK, F)
        print('已还原:', F)
    else:
        print('无备份,未改动')
    sys.exit()

if MARK in src:
    print('已打过 patch,跳过:', F)
    sys.exit()

assert OLD in src, '目标代码未找到,ms-swift 版本可能不同,请人工确认 _processor 内容'
if not os.path.exists(BAK):
    shutil.copy(F, BAK)

# helper 插到 class IterablePackingDataset 之前
anchor = 'class IterablePackingDataset('
assert anchor in src
src = src.replace(anchor, HELPER.lstrip('\n') + '\n' + anchor, 1)
src = src.replace(OLD, NEW, 1)
open(F, 'w').write(src)

print('patch 成功:', F)
print('备份    :', BAK)
print('验证    :', 'grep -n "PATCH bf16" ' + F)
