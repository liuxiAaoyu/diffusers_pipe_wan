# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.

# import debugpy

# debugpy.listen(("0.0.0.0", 7779))
# print("Debugger attached, running…")
# debugpy.wait_for_client()  # 连接前阻塞，可选

import argparse
import os


# export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/cuda/lib64
#/home/node-user/.local/lib/python3.10/site-packages
# export CPLUS_INCLUDE_PATH=$CPLUS_INCLUDE_PATH:/usr/local/cuda/include/
# export PATH=$PATH:/usr/local/cuda/bin:/usr/local/cuda/nvvm/bin
# export C_INCLUDE_PATH=$C_INCLUDE_PATH:/usr/local/cuda/include/

import wandb
from datetime import datetime, timezone
import shutil
import glob
import time
import random
import json
import inspect
from pathlib import Path
from collections import defaultdict

import toml
import deepspeed
from deepspeed import comm as dist
from deepspeed.runtime.pipe import module as ds_pipe_module
from deepspeed.runtime.pipe.topology import PipeDataParallelTopology
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import multiprocess as mp
import numpy as np

# Import both dataset utilities
import utils.dataset
import utils.dataset_xy_control_inpainting_qwen
import utils.dataset_jsonl
from utils import common
from utils.common import is_main_process, get_rank, DTYPE_MAP, empty_cuda_cache
import utils.saver
from utils.isolate_rng import isolate_rng
from utils.patches import apply_patches
from utils.unsloth_utils import unsloth_checkpoint
from utils.pipeline import ManualPipelineModule

wandb_enable = False

TIMESTEP_QUANTILES_FOR_EVAL = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

parser = argparse.ArgumentParser()
parser.add_argument('--config', help='Path to TOML configuration file.')
parser.add_argument('--local_rank', type=int, default=-1, help='local rank passed from distributed launcher')
parser.add_argument(
    '--resume_from_checkpoint',
    nargs='?',
    const=True,
    default=None,
    help='resume training from checkpoint. If no value is provided, resume from the most recent checkpoint. If a folder name is provided, resume from that specific folder.',
)
parser.add_argument(
    '--regenerate_cache',
    action='store_true',
    default=None,
    help='Force regenerate cache. Useful if none of the files have changed but their contents have, e.g. modified captions.',
)
parser.add_argument('--cache_only', action='store_true', default=None, help='Cache model inputs then exit.')
parser.add_argument('--i_know_what_i_am_doing', action='store_true', default=None, help="Skip certain checks and overrides. You may end up using settings that won't work.")
parser.add_argument('--master_port', type=int, default=29508, help='Master port for distributed training')
parser.add_argument('--dump_dataset', type=Path, default=None, help='Decode cached latents and dump the dataset to this directory.')
parser = deepspeed.add_config_arguments(parser)
args = parser.parse_args()


class DummyOptimizer(torch.optim.Optimizer):
    def __init__(self):
        self.state = defaultdict(dict)
        self.param_groups = []

    def step(self, closure=None):
        pass

    def zero_grad(self, set_to_none: bool = True):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, state_dict):
        pass


# Monkeypatch this so it counts all layer parameters, not just trainable parameters.
# This helps it divide the layers between GPUs more evenly when training a LoRA.
def _count_all_layer_params(self):
    param_counts = [0] * len(self._layer_specs)
    for idx, layer in enumerate(self._layer_specs):
        if isinstance(layer, ds_pipe_module.LayerSpec):
            l = layer.build()
            param_counts[idx] = sum(p.numel() for p in l.parameters())
        elif isinstance(layer, nn.Module):
            param_counts[idx] = sum(p.numel() for p in layer.parameters())
    return param_counts


ds_pipe_module.PipelineModule._count_layer_params = _count_all_layer_params


def set_config_defaults(config):
    # Force the user to set this. If we made it a default of 1, it might use a lot of disk space.
    assert 'save_every_n_epochs' in config or 'save_every_n_steps' in config

    config.setdefault('pipeline_stages', 1)
    config.setdefault('activation_checkpointing', False)
    config['reentrant_activation_checkpointing'] = config['activation_checkpointing'] == 'unsloth'
    config.setdefault('warmup_steps', 0)
    if 'save_dtype' in config:
        config['save_dtype'] = DTYPE_MAP[config['save_dtype']]

    model_config = config['model']
    model_dtype_str = model_config['dtype']
    model_config['dtype'] = DTYPE_MAP[model_dtype_str]
    if transformer_dtype := model_config.get('transformer_dtype', None):
        model_config['transformer_dtype'] = DTYPE_MAP.get(transformer_dtype, transformer_dtype)
    model_config.setdefault('guidance', 1.0)

    if 'adapter' in config:
        adapter_config = config['adapter']
        adapter_type = adapter_config['type']
        if adapter_config['type'] == 'lora':
            if 'alpha' in adapter_config:
                raise NotImplementedError(
                    'This script forces alpha=rank to make the saved LoRA format simpler and more predictable with downstream inference programs. Please remove alpha from the config.'
                )
            adapter_config['alpha'] = adapter_config['rank']
            adapter_config.setdefault('dropout', 0.0)
            adapter_config.setdefault('dtype', model_dtype_str)
            adapter_config['dtype'] = DTYPE_MAP[adapter_config['dtype']]
        else:
            raise NotImplementedError(f'Adapter type {adapter_type} is not implemented')

    config.setdefault('logging_steps', 1)
    config.setdefault('eval_datasets', [])
    config.setdefault('eval_gradient_accumulation_steps', 1)
    config.setdefault('eval_every_n_steps', None)
    config.setdefault('eval_every_n_epochs', None)
    config.setdefault('eval_before_first_step', True)


def get_most_recent_run_dir(output_dir):
    return list(sorted(glob.glob(os.path.join(output_dir, '*'))))[-1]


def print_model_info(model):
    if not is_main_process():
        return
    print(model)
    for name, module in model.named_modules():
        print(f'{type(module)}: {name}')
        for pname, p in module.named_parameters(recurse=False):
            print(pname)
            print(p.dtype)
            print(p.device)
            print(p.requires_grad)
            print()


# Need to preload all micro batches since pulling from the dataloader does IPC between the
# first and last stage. Can't do that during the train or inference pipeline schedule execution
# because it conflicts with the send / recv steps.
def get_data_iterator_for_step(dataloader, engine, num_micro_batches=None):
    num_micro_batches = num_micro_batches or engine.micro_batches
    if not (engine.is_first_stage() or engine.is_last_stage()):
        return None
    dataloader_iter = iter(dataloader)
    # print(dist.get_rank(),'num_micro_batches length', num_micro_batches)
    items = [next(dataloader_iter) for _ in range(num_micro_batches)]
    return iter(items)


def evaluate_single(model_engine, eval_dataloader, eval_gradient_accumulation_steps, quantile, pbar=None):
    eval_dataloader.set_eval_quantile(quantile)
    total_loss = 0
    count = 0
    while True:
        model_engine.reset_activation_shape()
        print('eval_dataloader length ', len(eval_dataloader))
        print('eval_gradient_accumulation_steps',eval_gradient_accumulation_steps)
        iterator = get_data_iterator_for_step(eval_dataloader, model_engine, num_micro_batches=eval_gradient_accumulation_steps)
        loss = model_engine.eval_batch(iterator, num_micro_batches=eval_gradient_accumulation_steps).item()
        eval_dataloader.sync_epoch()
        if pbar:
            pbar.update(1)
        total_loss += loss
        count += 1
        if eval_dataloader.epoch == 2:
            break

    eval_dataloader.reset()
    return total_loss / count


def _evaluate(model_engine, eval_dataloaders, tb_writer, step, eval_gradient_accumulation_steps):
    pbar_total = 0
    pbar_total += len(eval_dataloaders) * len(TIMESTEP_QUANTILES_FOR_EVAL) // eval_gradient_accumulation_steps
    if is_main_process():
        print('Running eval')
        pbar = tqdm(total=pbar_total)
    else:
        pbar = None
    name='eval'
    start = time.time()
    losses = []
    for quantile in TIMESTEP_QUANTILES_FOR_EVAL:
        loss = evaluate_single(model_engine, eval_dataloaders, eval_gradient_accumulation_steps, quantile, pbar=pbar)
        losses.append(loss)
        if is_main_process():
            tb_writer.add_scalar(f'{name}/loss_quantile_{quantile:.2f}', loss, step)
            if wandb_enable:
                wandb.log({f'{name}/loss_quantile_{quantile:.2f}': loss, 'step': step})
    avg_loss = sum(losses) / len(losses)
    if is_main_process():
        tb_writer.add_scalar(f'{name}/loss', avg_loss, step)
        if wandb_enable:
            wandb.log({f'{name}/loss': avg_loss, 'step': step})

    duration = time.time() - start
    if is_main_process():
        tb_writer.add_scalar('eval/eval_time_sec', duration, step)
        if wandb_enable:
            wandb.log({'eval/eval_time_sec': duration, 'step': step})
        pbar.close()


def evaluate(model, model_engine, eval_dataloaders, tb_writer, step, eval_gradient_accumulation_steps, disable_block_swap):
    if len(eval_dataloaders) == 0:
        return
    empty_cuda_cache()
    model.prepare_block_swap_inference(disable_block_swap=disable_block_swap)
    with torch.no_grad(), isolate_rng():
        seed = get_rank()
        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        _evaluate(model_engine, eval_dataloaders, tb_writer, step, eval_gradient_accumulation_steps)
    empty_cuda_cache()
    model.prepare_block_swap_training()


def distributed_init(args):
    """Initialize distributed training environment."""
    world_size = int(os.getenv('WORLD_SIZE', '1'))
    rank = int(os.getenv('RANK', '0'))
    local_rank = args.local_rank

    # Set environment variables for distributed training
    os.environ['MASTER_ADDR'] = os.getenv('MASTER_ADDR', 'localhost')
    os.environ['MASTER_PORT'] = str(args.master_port)

    return world_size, rank, local_rank


def get_prodigy_d(optimizer):
    d = 0
    for group in optimizer.param_groups:
        d += group['d']
    return d / len(optimizer.param_groups)


def _get_automagic_lrs(optimizer):
    lrs = []
    for group in optimizer.param_groups:
        for p in group['params']:
            state = optimizer.state[p]
            lr = optimizer._get_lr(group, state)
            lrs.append(lr)
    lrs = torch.stack(lrs)
    return lrs, lrs.mean()


if __name__ == '__main__':
    apply_patches()

    # needed for broadcasting Queue in dataset.py
    mp.current_process().authkey = b'afsaskgfdjh4'

    with open(args.config) as f:
        # Inline TOML tables are not pickleable, which messes up the multiprocessing dataset stuff. This is a workaround.
        config = json.loads(json.dumps(toml.load(f)))

    set_config_defaults(config)
    common.AUTOCAST_DTYPE = config['model']['dtype']

    # Initialize distributed environment before deepspeed
    world_size, rank, local_rank = distributed_init(args)
    print('world_size %d, rank%d, local_rank%d'%(world_size, rank, local_rank))



    local_rank = int(os.environ["LOCAL_RANK"])   # 
    torch.cuda.set_device(local_rank)
    # needed for broadcasting Queue in dataset.py
    # torch.cuda.set_device(dist.get_rank())
    
    # # 2. 用 PyTorch 原生接口把 device_id 明确告诉 NCCL
    # torch.distributed.init_process_group(
    #     backend="nccl",
    #     init_method="env://",      # DeepSpeed 已帮我们设好环境变量
    #     device_id=torch.device(f"cuda:{local_rank}")
    # )
    
    # Now initialize deepspeed
    deepspeed.init_distributed()

    resume_from_checkpoint = args.resume_from_checkpoint if args.resume_from_checkpoint is not None else config.get('resume_from_checkpoint', False)
    regenerate_cache = args.regenerate_cache if args.regenerate_cache is not None else config.get('regenerate_cache', False)

    model_type = config['model']['type']

    if model_type == 'flux':
        from models import flux

        model = flux.FluxPipeline(config)
    elif model_type == 'ltx-video':
        from models import ltx_video

        model = ltx_video.LTXVideoPipeline(config)
    elif model_type == 'hunyuan-video':
        from models import hunyuan_video

        model = hunyuan_video.HunyuanVideoPipeline(config)
    elif model_type == 'sdxl':
        from models import sdxl

        model = sdxl.SDXLPipeline(config)
    elif model_type == 'cosmos':
        from models import cosmos

        model = cosmos.CosmosPipeline(config)
    elif model_type == 'lumina_2':
        from models import lumina_2

        model = lumina_2.Lumina2Pipeline(config)
    elif model_type == 'wan':
        from models import wan

        model = wan.WanPipeline(config)
    elif model_type == 'chroma':
        from models import chroma

        model = chroma.ChromaPipeline(config)
    elif model_type == 'hidream':
        from models import hidream

        model = hidream.HiDreamPipeline(config)
    elif model_type == 'sd3':
        from models import sd3

        model = sd3.SD3Pipeline(config)
    elif model_type == 'cosmos_predict2':
        from models import cosmos_predict2

        model = cosmos_predict2.CosmosPredict2Pipeline(config)
    elif model_type == 'omnigen2':
        from models import omnigen2
        model = omnigen2.OmniGen2Pipeline(config)
    elif model_type == 'magref':
        from models import xy_magref_vae_t5
        model = xy_magref_vae_t5.WanPipeline(config)
    elif model_type == 'vace':
        from models import xy_vace_inpainting
        model = xy_vace_inpainting.VACEWanPipeline(config)
    elif model_type == 'wan_control':
        from models import xy_control_ref_inpainting
        model = xy_control_ref_inpainting.WanControlPipeline(config)
    elif model_type == 'wan_fun_inpainting_ref':
        from models import xy_fun_inpainting_ref
        model = xy_fun_inpainting_ref.WanControlPipeline(config)
    elif model_type == 'qwen_image':
        from models import qwen_image_controlnet
        model = qwen_image_controlnet.QwenImagePipeline(config)
        
    else:
        raise NotImplementedError(f'Model type {model_type} is not implemented')

    # import sys, PIL
    # test_image = sys.argv[1]
    # with torch.no_grad():
    #     vae = model.get_vae().to('cuda')
    #     latents = dataset.encode_pil_to_latents(PIL.Image.open(test_image), vae)
    #     pil_image = dataset.decode_latents_to_pil(latents, vae)
    #     pil_image.save('test.jpg')
    # quit()

    # --- Dynamic dataset_util selection logic ---
    
    dataset_util = utils.dataset_xy_control_inpainting_qwen
    print("Using default dataset for data loading.")
    # --- End dynamic dataset_util selection logic ---

    gradient_release = config['optimizer'].get('gradient_release', False)
    ds_config = {
        # 'train_micro_batch_size_per_gpu': config.get('micro_batch_size_per_gpu', 2),
        # 'gradient_accumulation_steps': config.get('gradient_accumulation_steps', 1),
        # Can't do gradient clipping with gradient release, since there are no grads at the end of the step anymore.
        'gradient_clipping': 0.0 if gradient_release else config.get('gradient_clipping', 1.0),
        'steps_per_print': config.get('steps_per_print', 1),
        
        
        # "train_batch_size": 96,
        "train_micro_batch_size_per_gpu": 2,
        "gradient_accumulation_steps": 2,

        # "fp16": { "enabled": True },

        # "zero_optimization": {
        #     "stage": 1                 #/* 只分片优化器状态，兼容 PP */
        # },
        # "zero_allow_untested_optimizer": True,

        # "tensor_parallel": {
        #     "enabled": True,
        #     "tp_size": 2               #/* 2-GPU 张量并行 */
        # },

        "pipeline_parallel": {
            "enabled": True,
            "pp_size": 2,             #/* 2 阶段流水线 */
            # "micro_batches": 8
        },

        # "optimizer": {
        #     "type": "AdamW",
        #     "params": { "lr": 1e-5, "betas": [0.9, 0.999], "eps": 1e-8 }
        # },
        # "scheduler":{
        #     "type": "WarmupLR",
        #     "params": {
        #         "warmup_min_lr": 0,
        #         "warmup_max_lr": 1e-5,
        #         "warmup_num_steps": 100,
        #     }
        # },
        

        "activation_checkpointing": {
            "partition_activations": True
        }
    }
    caching_batch_size = config.get('caching_batch_size', 1)
    
    
    print('loading dataset json file')
    # items = json.load(open('/GPFS/data/cache/prompt_laion_subject_1M.json','r'))
    # items = json.load(open('/GPFS/data/cache/tmp_seg_MUSARGEN_60w_laion_1M_mj_18W_ptx_13w_dalle3_14w_ideogram_5w_subjeck_6w.json','r'))
    # items = json.load(open('/GPFS/data/cache/tmp_MUSARGEN_anyinsert_subjects200kpair_mj_ptx_100w.json','r'))
    items = json.load(open('/GPFS/data/cache/tmp_MUSARGEN_anyinsert_subjects200kpair_mj_ptx_100w.json','r'))
    
    # items = json.load(open('/GPFS/xy/code/_train/FLUX_Kontext/subjectX2I_MUSARGEN_type.json','r'))
    # items = []
    # for idx,i in enumerate(tmp_items):
    #     if idx in [465587, 907855]:
    #         print(i)
    #         items.append(i)
    items = items[:4]*100
    print(len(items))
    bucket_size = {1: [512, 512], 
            # 2: [1024, 256], 3: [1008, 256], 4: [992, 256], 5: [976, 256], 6: [960, 256], 
            # 7: [960, 272], 8: [944, 272], 9: [928, 272], 10: [912, 272], 11: [896, 272], 
            # 12: [896, 288], 13: [880, 288], 14: [864, 288], 15: [848, 288], 
            16: [848, 304], 17: [832, 304], 18: [816, 304], 
            19: [816, 320], 20: [800, 320], 21: [784, 320], 22: [768, 320], 23: [768, 336], 24: [752, 336], 25: [736, 336], 
            26: [736, 352], 27: [720, 352], 28: [704, 352], 29: [704, 368], 30: [688, 368], 31: [672, 368], 32: [672, 384], 
            33: [656, 384], 34: [640, 384], 35: [640, 400], 36: [624, 400], 37: [624, 416], 38: [608, 416], 39: [592, 416], 
            40: [592, 432], 41: [576, 432], 42: [576, 448], 43: [560, 448], 44: [560, 464], 45: [544, 464], 46: [544, 480], 
            47: [528, 480], 48: [528, 496], 49: [512, 496], 50: [496, 512], 51: [496, 528], 52: [480, 528], 53: [480, 544], 
            54: [464, 544], 55: [464, 560], 56: [448, 560], 57: [448, 576], 58: [432, 576], 59: [432, 592], 60: [416, 592], 
            61: [416, 608], 62: [416, 624], 63: [400, 624], 64: [400, 640], 65: [384, 640], 66: [384, 656], 67: [384, 672], 
            68: [368, 672], 69: [368, 688], 70: [368, 704], 71: [352, 704], 72: [352, 720], 73: [352, 736], 74: [336, 736], 
            75: [336, 752], 76: [336, 768], 77: [320, 768], 78: [320, 784], 79: [320, 800], 80: [320, 816], 81: [304, 816], 
            82: [304, 832], 83: [304, 848], 
            # 84: [288, 848], 85: [288, 864], 86: [288, 880], 87: [288, 896], 
            # 88: [272, 896], 89: [272, 912], 90: [272, 928], 91: [272, 944], 92: [272, 960], 
            # 93: [256, 960], 94: [256, 976], 95: [256, 992], 96: [256, 1008], 97: [256, 1024]
        }
    bucket_size = {1: [1024, 1024], 
            # 2: [2048, 512], 3: [2032, 512], 4: [2016, 512], 5: [2000, 512], 6: [1984, 512], 
            # 7: [1984, 528], 8: [1968, 528], 9: [1952, 528], 10: [1936, 528], 11: [1920, 528], 
            # 12: [1920, 544], 13: [1904, 544], 14: [1888, 544], 15: [1872, 544], 16: [1872, 560], 17: [1856, 560], 18: [1840, 560], 19: [1824, 560], 20: [1808, 560], 
            # 21: [1808, 576], 22: [1792, 576], 23: [1776, 576], 24: [1760, 576], 25: [1760, 592], 26: [1744, 592], 
            27: [1728, 592], 28: [1712, 592], 
            29: [1712, 608], 30: [1696, 608], 31: [1680, 608], 32: [1680, 624], 33: [1664, 624], 34: [1648, 624], 35: [1632, 624], 36: [1632, 640], 
            37: [1616, 640], 38: [1600, 640], 39: [1584, 640], 40: [1584, 656], 41: [1568, 656], 42: [1552, 656], 43: [1552, 672], 44: [1536, 672], 
            45: [1520, 672], 46: [1520, 688], 47: [1504, 688], 48: [1488, 688], 49: [1488, 704], 50: [1472, 704], 51: [1456, 704], 52: [1456, 720],
            53: [1440, 720], 54: [1424, 720], 55: [1424, 736], 56: [1408, 736], 57: [1392, 736], 58: [1392, 752], 59: [1376, 752], 60: [1360, 752], 
            61: [1360, 768], 62: [1344, 768], 63: [1328, 768], 64: [1328, 784], 65: [1312, 784], 66: [1296, 784], 67: [1296, 800], 68: [1280, 800], 
            69: [1280, 816], 70: [1264, 816], 71: [1248, 816], 72: [1248, 832], 73: [1232, 832], 74: [1232, 848], 75: [1216, 848], 76: [1200, 848], 
            77: [1200, 864], 78: [1184, 864], 79: [1184, 880], 80: [1168, 880], 81: [1168, 896], 82: [1152, 896], 83: [1136, 896], 84: [1136, 912], 
            85: [1120, 912], 86: [1120, 928], 87: [1104, 928], 88: [1104, 944], 89: [1088, 944], 90: [1088, 960], 91: [1072, 960], 92: [1072, 976], 
            93: [1056, 976], 94: [1056, 992], 95: [1040, 992], 96: [1040, 1008], 97: [1024, 1008], 98: [1008, 1024], 99: [1008, 1040], 100: [992, 1040], 
            101: [992, 1056], 102: [976, 1056], 103: [976, 1072], 104: [960, 1072], 105: [960, 1088], 106: [944, 1088], 107: [944, 1104], 108: [928, 1104], 
            109: [928, 1120], 110: [912, 1120], 111: [912, 1136], 112: [896, 1136], 113: [896, 1152], 114: [896, 1168], 115: [880, 1168], 116: [880, 1184], 
            117: [864, 1184], 118: [864, 1200], 119: [848, 1200], 120: [848, 1216], 121: [848, 1232], 122: [832, 1232], 123: [832, 1248], 124: [816, 1248], 
            125: [816, 1264], 126: [816, 1280], 127: [800, 1280], 128: [800, 1296], 129: [784, 1296], 130: [784, 1312], 131: [784, 1328], 132: [768, 1328], 
            133: [768, 1344], 134: [768, 1360], 135: [752, 1360], 136: [752, 1376], 137: [752, 1392], 138: [736, 1392], 139: [736, 1408], 140: [736, 1424], 
            141: [720, 1424], 142: [720, 1440], 143: [720, 1456], 144: [704, 1456], 145: [704, 1472], 146: [704, 1488], 147: [688, 1488], 148: [688, 1504], 
            149: [688, 1520], 150: [672, 1520], 151: [672, 1536], 152: [672, 1552], 153: [656, 1552], 154: [656, 1568], 155: [656, 1584], 156: [640, 1584], 
            157: [640, 1600], 158: [640, 1616], 159: [640, 1632], 160: [624, 1632], 161: [624, 1648], 162: [624, 1664], 163: [624, 1680], 164: [608, 1680], 
            165: [608, 1696], 166: [608, 1712], 167: [592, 1712], 168: [592, 1728], 
            169: [896, 768], 170:[768, 896]
            # 169: [592, 1744], 170: [592, 1760], 171: [576, 1760], 172: [576, 1776], 
            # 173: [576, 1792], 174: [576, 1808], 175: [560, 1808], 176: [560, 1824], 177: [560, 1840], 178: [560, 1856], 179: [560, 1872], 180: [544, 1872], 
            # 181: [544, 1888], 182: [544, 1904], 183: [544, 1920], 184: [528, 1920], 185: [528, 1936], 186: [528, 1952], 187: [528, 1968], 188: [528, 1984], 
            # 189: [512, 1984], 190: [512, 2000], 191: [512, 2016], 192: [512, 2032], 193: [512, 2048]
        }
    # bucket_size = {1:[512,448]}
    bucket_ratio = {k: v[1]/v[0] for k,v in bucket_size.items()}
    
    train_data = dataset_util.AspectRatioMyDataset(items_data=items, aspect_ratio=bucket_size, reslution=1024)
    
    eval_dataset_util = utils.dataset_xy_control_inpainting_qwen
    tmp=[items[-1]]*10
    eval_data = dataset_util.AspectRatioMyDataset(items_data=tmp, aspect_ratio=bucket_size, reslution=1024)



    model.load_diffusion_model()

    if adapter_config := config.get('adapter', None):
        model.configure_adapter(adapter_config)
        is_adapter = True
        if init_from_existing := adapter_config.get('init_from_existing', None):
            model.load_adapter_weights(init_from_existing)
    else:
        is_adapter = False

    # if this is a new run, create a new dir for it
    if not resume_from_checkpoint and is_main_process():
        run_dir = os.path.join(config['output_dir'], datetime.now(timezone.utc).strftime('%Y%m%d_%H-%M-%S'))
        os.makedirs(run_dir, exist_ok=True)
        shutil.copy(args.config, run_dir)
        # shutil.copy(config['dataset'], run_dir)
        for eval_dataset in config['eval_datasets']:
            shutil.copy(eval_dataset['config'], run_dir)
    # wait for all processes then get the most recent dir (may have just been created)
    dist.barrier()
    if resume_from_checkpoint is True:  # No specific folder provided, use most recent
        run_dir = get_most_recent_run_dir(config['output_dir'])
    elif isinstance(resume_from_checkpoint, str):  # Specific folder provided
        run_dir = os.path.join(config['output_dir'], resume_from_checkpoint)
        if not os.path.exists(run_dir):
            raise ValueError(f"Checkpoint directory {run_dir} does not exist")
    else:  # Not resuming, use most recent (newly created) dir
        run_dir = get_most_recent_run_dir(config['output_dir'])

    # WandB logging
    wandb_enable = config.get('monitoring', {}).get('enable_wandb', False)
    if wandb_enable:
        wandb_api_key = config['monitoring']['wandb_api_key']
        wandb_tracker = config['monitoring']['wandb_tracker_name']
        wandb_run_name = config['monitoring']['wandb_run_name']
        logging_dir = run_dir
        wandb.login(key=wandb_api_key)
        wandb.init(project=wandb_tracker, name=wandb_run_name, config=config, dir=logging_dir)

    # # Block swapping
    # if blocks_to_swap := config.get('blocks_to_swap', 0):
    #     assert config['pipeline_stages'] == 1, 'Block swapping only works with pipeline_stages=1'
    #     assert 'adapter' in config, 'Block swapping only works when training LoRA'

    #     # Don't automatically move to GPU, we'll do that ourselves.
    #     def to(self, *args, **kwargs):
    #         pass

    #     deepspeed.pipe.PipelineModule.to = to
    #     model.enable_block_swap(blocks_to_swap)

    layers = model.to_layers()
    additional_pipeline_module_kwargs = {}
    activation_checkpointing = config['activation_checkpointing']
    if activation_checkpointing:
        if activation_checkpointing == True:
            # TODO: block swapping doesn't work with Deepspeed non-reentrant checkpoint, but PyTorch native one is fine. Some
            # weights end up on CPU where they shouldn't. Why? Are we giving anything up by not using the Deepspeed implementation?
            # checkpoint_func = deepspeed.checkpointing.non_reentrant_checkpoint
            from functools import partial

            checkpoint_func = partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
        elif activation_checkpointing == 'unsloth':
            checkpoint_func = unsloth_checkpoint
        else:
            raise NotImplementedError(f'activation_checkpointing={activation_checkpointing} is not implemented')
        additional_pipeline_module_kwargs.update(
            {
                'activation_checkpoint_interval': 1,
                'checkpointable_layers': model.checkpointable_layers,
                'activation_checkpoint_func': checkpoint_func,
            }
        )
    # from deepspeed.runtime.pipe.topology import ProcessTopology
    # # 定义设备拓扑
    # topology = ProcessTopology(axes=['stage', 'pipe', 'data'], dims=[2, 1, 1])

    num_stages = config.get('pipeline_stages', 1)
    partition_method = config.get('partition_method', 'parameters')
    # partition_split = config.get('partition_split', [len(layers) / num_stages])
    partition_split = config.get('partition_split', [8])
    
    pipeline_model = ManualPipelineModule(
        layers=layers,
        num_stages=num_stages,
        # partition_method=custom_partition,
        partition_method=partition_method,
        
        # partition_method='manual',
        # manual_partition_split=partition_split,
        # manual_partition_split=[12,22,32],
        loss_fn=model.get_loss_fn(),
        # topology=topology,
        **additional_pipeline_module_kwargs,
    )
    parameters_to_train = [p for p in pipeline_model.parameters() if p.requires_grad]
    print(dist.get_rank(), 'num of parameters to train', len(parameters_to_train))

        
    def get_optimizer(model_parameters):
        if len(model_parameters) == 0:
            return DummyOptimizer()

        optim_config = config['optimizer']
        optim_type = optim_config['type']
        optim_type_lower = optim_type.lower()

        args = []
        kwargs = {k: v for k, v in optim_config.items() if k not in ['type', 'gradient_release']}

        if optim_type_lower == 'adamw':
            # TODO: fix this. I'm getting "fatal error: cuda_runtime.h: No such file or directory"
            # when Deepspeed tries to build the fused Adam extension.
            # klass = deepspeed.ops.adam.FusedAdam
            klass = torch.optim.AdamW
        elif optim_type_lower == 'adamw8bit':
            import bitsandbytes

            klass = bitsandbytes.optim.AdamW8bit
        elif optim_type_lower == 'adamw_optimi':
            import optimi

            klass = optimi.AdamW
        elif optim_type_lower == 'stableadamw':
            import optimi

            klass = optimi.StableAdamW
        elif optim_type_lower == 'sgd':
            klass = torch.optim.SGD
        elif optim_type_lower == 'adamw8bitkahan':
            from optimizers import adamw_8bit

            klass = adamw_8bit.AdamW8bitKahan
        elif optim_type_lower == 'offload':
            from torchao.prototype.low_bit_optim import CPUOffloadOptimizer

            klass = CPUOffloadOptimizer
            args.append(torch.optim.AdamW)
            kwargs['fused'] = True
        elif optim_type_lower == 'automagic':
            from optimizers import automagic

            klass = automagic.Automagic
        else:
            import pytorch_optimizer

            klass = getattr(pytorch_optimizer, optim_type)

        if optim_config.get('gradient_release', False):
            # Prevent deepspeed from logging every single param group lr
            def _report_progress(self, step):
                lr = self.get_lr()
                mom = self.get_mom()
                deepspeed.utils.logging.log_dist(f"step={step}, skipped={self.skipped_steps}, lr={lr[0]}, mom={mom[0]}", ranks=[0])

            deepspeed.runtime.engine.DeepSpeedEngine._report_progress = _report_progress

            # Deepspeed executes all the code to reduce grads across data parallel ranks even if the DP world size is 1.
            # As part of this, any grads that are None are set to zeros. We're doing gradient release to save memory,
            # so we have to avoid this.
            def _exec_reduce_grads(self):
                assert self.mpu.get_data_parallel_world_size() == 1, 'When using gradient release, data parallel world size must be 1. Make sure pipeline_stages = num_gpus.'
                return

            deepspeed.runtime.pipe.engine.PipelineEngine._INSTRUCTION_MAP[deepspeed.runtime.pipe.schedule.ReduceGrads] = _exec_reduce_grads

            # When pipelining multiple forward and backward passes, normally updating the parameter in-place causes an error when calling
            # backward() on future micro-batches. But we can modify .data directly so the autograd engine doesn't detect in-place modifications.
            # TODO: this is unbelievably hacky and not mathematically sound, I'm just seeing if it works at all.
            def add_(self, *args, **kwargs):
                self.data.add_(*args, **kwargs)

            for p in model_parameters:
                p.add_ = add_.__get__(p)

            if 'foreach' in inspect.signature(klass).parameters:
                kwargs['foreach'] = False

            # We're doing an optimizer step for each micro-batch. Scale momentum and EMA betas so that the contribution
            # decays at the same rate it would if we were doing one step per batch like normal.
            # Reference: https://alexeytochin.github.io/posts/batch_size_vs_momentum/batch_size_vs_momentum.html
            gas = ds_config['gradient_accumulation_steps']
            if 'betas' in kwargs:
                for i in range(len(kwargs['betas'])):
                    kwargs['betas'][i] = kwargs['betas'][i] ** (1 / gas)
            if 'momentum' in kwargs:
                kwargs['momentum'] = kwargs['momentum'] ** (1 / gas)

            optimizer_dict = {}
            for pg in model.get_param_groups(model_parameters):
                param_kwargs = kwargs.copy()
                if isinstance(pg, dict):
                    # param group
                    for p in pg['params']:
                        param_kwargs['lr'] = pg['lr']
                        optimizer_dict[p] = klass([p], **param_kwargs)
                else:
                    # param
                    optimizer_dict[pg] = klass([pg], **param_kwargs)

            def optimizer_hook(p):
                optimizer_dict[p].step()
                optimizer_dict[p].zero_grad()

            for p in model_parameters:
                p.register_post_accumulate_grad_hook(optimizer_hook)

            from optimizers import gradient_release

            return gradient_release.GradientReleaseOptimizerWrapper(list(optimizer_dict.values()))
        else:
            model_parameters = model.get_param_groups(model_parameters)
            return klass(model_parameters, *args, **kwargs)

    model_engine, optimizer, _, _ = deepspeed.initialize(
        args=args,
        model=pipeline_model,
        model_parameters=parameters_to_train,
        optimizer=get_optimizer,
        config=ds_config,
    )
    model.model_engine = model_engine
    if model_engine.is_pipe_parallel:
        grid = model_engine.grid
        model_engine.first_last_stage_group = dist.new_group(ranks=[grid.pp_group[0], grid.pp_group[-1]])

    lr_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
    if config['warmup_steps'] > 0:
        warmup_steps = config['warmup_steps']
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1 / warmup_steps, total_iters=warmup_steps)
        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup_scheduler, lr_scheduler], milestones=[warmup_steps])
    model_engine.lr_scheduler = lr_scheduler

    train_data.post_init(
        model_engine.grid.get_data_parallel_rank(),
        model_engine.grid.get_data_parallel_world_size(),
        model_engine.train_micro_batch_size_per_gpu(),
        model_engine.gradient_accumulation_steps(),
        config.get('image_micro_batch_size_per_gpu', model_engine.train_micro_batch_size_per_gpu()),
    )
    
    eval_data.post_init(
        model_engine.grid.get_data_parallel_rank(),
        model_engine.grid.get_data_parallel_world_size(),
        config.get('eval_micro_batch_size_per_gpu', 1),
        config['eval_gradient_accumulation_steps'],
        config.get('image_eval_micro_batch_size_per_gpu', config.get('eval_micro_batch_size_per_gpu', 1)),
    )

    # Might be useful because we set things in fp16 / bf16 without explicitly enabling Deepspeed fp16 mode.
    # Unsure if really needed.
    communication_data_type = config['lora']['dtype'] if 'lora' in config else config['model']['dtype']
    model_engine.communication_data_type = communication_data_type

    train_dataloader = dataset_util.PipelineDataLoader(train_data, model_engine, model_engine.gradient_accumulation_steps(), model, num_dataloader_workers=4)

    step = 1
    # make sure to do this before calling model_engine.set_dataloader(), as that method creates an iterator
    # which starts creating dataloader internal state
    if resume_from_checkpoint:
        load_path, client_state = model_engine.load_checkpoint(
            run_dir,
            load_module_strict=False,
            load_lr_scheduler_states='force_constant_lr' not in config,
        )
        dist.barrier()  # just so the print below doesn't get swamped
        assert load_path is not None
        train_dataloader.load_state_dict(client_state['custom_loader'])
        step = client_state['step'] + 1
        del client_state
        if is_main_process():
            print(f'Resuming training from checkpoint. Resuming at epoch: {train_dataloader.epoch}, step: {step}')

    if 'force_constant_lr' in config:
        model_engine.lr_scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0)
        for pg in optimizer.param_groups:
            pg['lr'] = config['force_constant_lr']

    steps_per_epoch = len(train_dataloader) // model_engine.gradient_accumulation_steps()
    model_engine.total_steps = steps_per_epoch * config['epochs']
    
    if is_main_process():
        print("The ttrain_micro_batch_size_per_gpu size is", model_engine.train_micro_batch_size_per_gpu() )
        print("The gradient_accumulation_steps  is", model_engine.gradient_accumulation_steps() )
        print("The get_world_size  is", dist.get_world_size())
        print("The total batch size is", model_engine.train_micro_batch_size_per_gpu() * model_engine.gradient_accumulation_steps() * dist.get_world_size())
        print("The total steps are", model_engine.total_steps)
        print("The total epochs are", config['epochs'])
        print("Steps per epoch:", steps_per_epoch)

    eval_dataloaders =  eval_dataset_util.PipelineDataLoader(eval_data, model_engine, config['eval_gradient_accumulation_steps'], model, num_dataloader_workers=0)
        

    epoch = train_dataloader.epoch
    tb_writer = SummaryWriter(log_dir=run_dir) if is_main_process() else None
    saver = utils.saver.Saver(args, config, is_adapter, run_dir, model, train_dataloader, model_engine, pipeline_model)

    disable_block_swap_for_eval = config.get('disable_block_swap_for_eval', False)
    # if config['eval_before_first_step'] and not resume_from_checkpoint:
    #     evaluate(model, model_engine, eval_dataloaders, tb_writer, 0, config['eval_gradient_accumulation_steps'], disable_block_swap_for_eval)

    # TODO: this is state we need to save and resume when resuming from checkpoint. It only affects logging.
    epoch_loss = 0
    num_steps = 0
    while True:
        # empty_cuda_cache()
        model_engine.reset_activation_shape()
        iterator = get_data_iterator_for_step(train_dataloader, model_engine)
        loss = model_engine.train_batch(iterator).item()
        epoch_loss += loss
        num_steps += 1
        train_dataloader.sync_epoch()

        new_epoch, checkpointed, saved = saver.process_epoch(epoch, step)
        finished_epoch = True if new_epoch != epoch else False

        if is_main_process() and step % config['logging_steps'] == 0:
            tb_writer.add_scalar(f'train/loss', loss, step)
            if wandb_enable:
                wandb.log({'train/loss': loss, 'step': step})
            if optimizer.__class__.__name__ == 'Prodigy':
                prodigy_d = get_prodigy_d(optimizer)
                tb_writer.add_scalar(f'train/prodigy_d', prodigy_d, step)
            if optimizer.__class__.__name__ == 'Automagic':
                lrs, avg_lr = _get_automagic_lrs(optimizer)
                tb_writer.add_histogram(f'train/automagic_lrs', lrs, step)
                tb_writer.add_scalar(f'train/automagic_avg_lr', avg_lr, step)

        if (config['eval_every_n_steps'] and step % config['eval_every_n_steps'] == 0) or (
            finished_epoch and config['eval_every_n_epochs'] and epoch % config['eval_every_n_epochs'] == 0
        ):
            evaluate(model, model_engine, eval_dataloaders, tb_writer, step, config['eval_gradient_accumulation_steps'], disable_block_swap_for_eval)

        if finished_epoch:
            if is_main_process():
                tb_writer.add_scalar(f'train/epoch_loss', epoch_loss / num_steps, epoch)
                if wandb_enable:
                    wandb.log({'train/epoch_loss': epoch_loss / num_steps, 'epoch': epoch})
            epoch_loss = 0
            num_steps = 0
            epoch = new_epoch
            if epoch is None:
                break

        saver.process_step(step)
        step += 1

    # Save final training state checkpoint and model, unless we just saved them.
    if not checkpointed:
        saver.save_checkpoint(step)
    if not saved:
        saver.save_model(f'epoch{epoch}')

    if is_main_process():
        print('TRAINING COMPLETE!')