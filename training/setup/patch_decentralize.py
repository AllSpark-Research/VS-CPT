#!/usr/bin/env python3
"""去中心化数据加载:每个 DP rank 读自己的分片,取消 src 的 pickle+scatter。
幂等,可 --revert。用法: python patch_decentralize.py [--revert]

原理:
  改前: 每个DP组的src读DP份数据 -> pickle -> scatter给全组   (单点瓶颈,负担∝DP)
  改后: 每个rank用 ds.shard(DP, dp_rank) 读自己那份 -> 直接用 (无pickle无scatter)
安全性:
  按 mpu.get_data_parallel_rank() 分片 => 同一TP组/PP组的rank dp_rank相同 => 拿到相同数据(必须)
  cyclic_iter 本身无限循环各自分片,不会因某rank耗尽而死锁
"""
import sys, os, shutil, importlib.util

def locate(mod):
    s = importlib.util.find_spec(mod)
    if not s or not s.origin:
        sys.exit('找不到 %s' % mod)
    return s.origin

F_UTILS = locate('swift.megatron.trainers.utils')   # build_streaming_dataloader
MARK = '_DECENTRALIZED_PATCH'

# ---- 新的 build_streaming_dataloader:分片 + 直通迭代器 ----
NEW_FUNC = '''

_DECENTRALIZED_PATCH = True


class _DirectDataLoader:
    """[PATCH] 去中心化:每rank直接迭代自己的分片,不做 pickle/scatter"""

    def __init__(self, base_dataloader, device=None):
        self.base_dataloader = base_dataloader
        self.device = device

    def __iter__(self):
        from swift.utils import to_device
        try:                                    # 探针(装了才有,没装则跳过)
            from swift.dataloader.dispatcher import _probe_dump
        except Exception:
            _probe_dump = None
        for data in self.base_dataloader:
            if data is None:
                break
            if self.device:
                data = to_device(data, self.device)
            if _probe_dump is not None:
                _probe_dump(data)
            yield data


def _shard_for_dp(dataset):
    """[PATCH] 按 DP rank 分片。必须用 data_parallel_rank(不是全局rank),
    否则同一TP/PP组的rank会拿到不同数据 -> 静默训错"""
    from megatron.core import mpu
    from swift.utils import get_logger
    logger = get_logger()
    try:
        dp_rank = mpu.get_data_parallel_rank()
        dp_size = mpu.get_data_parallel_world_size()
    except Exception as e:
        logger.warning('[PATCH] 拿不到DP信息,退回不分片: %s' % e)
        return dataset, 1, 0
    if dp_size <= 1:
        return dataset, dp_size, dp_rank
    # 用 split_dataset_by_node 而非 ds.shard():
    #   ds.shard(contiguous=True)  -> 按字母序连续切,dp0全图文/dp1全文本,类别隔离
    #   ds.shard(contiguous=False) -> 类别均衡但体量失衡(DP=8时达60:1),小分片被反复过采样
    #   split_dataset_by_node      -> 逐样本跨步分配,类别+体量都均衡;
    #                                 代价仅是各rank都解析全部jsonl(跳过的样本不会decode图片,开销<1%)
    from datasets.distributed import split_dataset_by_node
    inner = getattr(dataset, 'dataset', None)   # IterablePackingDataset.dataset = HF IterableDataset
    target = inner if inner is not None else dataset
    try:
        sharded = split_dataset_by_node(target, rank=dp_rank, world_size=dp_size)
    except Exception as e:
        logger.warning('[PATCH] split_dataset_by_node 失败,未分片: %s' % e)
        return dataset, dp_size, dp_rank
    if inner is not None:
        dataset.dataset = sharded
    else:
        dataset = sharded
    logger.info('[PATCH] DP分片(split_by_node): dp_rank=%d/%d, num_shards %s -> %s'
                % (dp_rank, dp_size, getattr(target, 'num_shards', None),
                   getattr(sharded, 'num_shards', None)))
    return dataset, dp_size, dp_rank

'''

OLD_BUILD = """def build_streaming_dataloader(args, dataset, collate_fn):"""
NEW_BUILD = """def build_streaming_dataloader(args, dataset, collate_fn):
    dataset, _dp_size, _dp_rank = _shard_for_dp(dataset)   # [PATCH] 去中心化分片"""

OLD_RET = """    return MegatronDataLoaderDispatcher(base_dataloader)"""
NEW_RET = """    if _dp_size > 1:
        return _DirectDataLoader(base_dataloader)          # [PATCH] 不再 pickle+scatter
    return MegatronDataLoaderDispatcher(base_dataloader)"""

src = open(F_UTILS).read()
BAK = F_UTILS + '.bak_decentral'

if '--revert' in sys.argv:
    if os.path.exists(BAK):
        shutil.copy(BAK, F_UTILS); print('已还原:', F_UTILS)
    else:
        print('无备份')
    sys.exit()

if MARK in src:
    print('已打过 patch,跳过:', F_UTILS); sys.exit()

assert OLD_BUILD in src, '未找到 build_streaming_dataloader'
assert OLD_RET in src, '未找到 return MegatronDataLoaderDispatcher(...)'
if not os.path.exists(BAK):
    shutil.copy(F_UTILS, BAK)

src = src.replace(OLD_BUILD, NEW_FUNC.lstrip('\n') + '\n' + NEW_BUILD, 1)
src = src.replace(OLD_RET, NEW_RET, 1)
open(F_UTILS, 'w').write(src)

import ast
ast.parse(src)   # 语法自检
print('去中心化 patch 成功:', F_UTILS)
print('备份:', BAK)
print('还原: python patch_decentralize.py --revert')
