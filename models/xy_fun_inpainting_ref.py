
import sys
import json
import math
import re
import os.path
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.abspath(os.path.dirname(__file__)), '../submodules/Wan2_1'))

import torch
from torch import nn
import torch.nn.functional as F
import safetensors
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
import torchvision.transforms as T
from PIL import Image
import imageio

from models.base import BasePipeline, PreprocessMediaFile, make_contiguous, make_contiguous_tuple
import logging
from utils.common import AUTOCAST_DTYPE, VIDEO_EXTENSIONS
from utils.offloading import ModelOffloader
import wan
from wan.modules.t5 import T5Encoder, T5Decoder, T5Model
from wan.modules.tokenizers import HuggingfaceTokenizer
from wan.modules.vae import WanVAE
from wan.modules.model import (
     sinusoidal_embedding_1d, WanLayerNorm, WanSelfAttention, WAN_CROSSATTENTION_CLASSES
)
from wan.modules.control_model import (
     WanControlModel
)
from wan.modules.clip import CLIPModel
from wan import configs as wan_configs
from safetensors.torch import load_file

KEEP_IN_HIGH_PRECISION = ['norm', 'bias', 'patch_embedding', 'text_embedding', 'time_embedding', 'time_projection', 'head', 'modulation']


class WanModelFromSafetensors(WanControlModel):
    @classmethod
    def from_pretrained(
        cls,
        weights_file,
        config_file,
        torch_dtype=torch.bfloat16,
        transformer_dtype=torch.bfloat16,
    ):
        with open(config_file, "r", encoding="utf-8") as f:
            config = json.load(f)

        config.pop("_class_name", None)
        config.pop("_diffusers_version", None)

        with init_empty_weights():
            model = cls(**config)

        state_dict = load_file(weights_file, device='cpu')
        state_dict = {
            re.sub(r'^model\.diffusion_model\.', '', k): v for k, v in state_dict.items()
        }

        for name, param in model.named_parameters():
            dtype_to_use = torch_dtype if any(keyword in name for keyword in KEEP_IN_HIGH_PRECISION) else transformer_dtype
            set_module_tensor_to_device(model, name, device='cpu', dtype=dtype_to_use, value=state_dict[name])

        return model

def vae_encode(tensor, vae):
    return vae.model.encode(tensor, vae.scale)

def umt5_keys_mapping_comfy(state_dict):
    import re
    # define key mappings rule
    def execute_mapping(original_key):
        # Token embedding mapping
        if original_key == "shared.weight":
            return "token_embedding.weight"

        # Final layer norm mapping
        if original_key == "encoder.final_layer_norm.weight":
            return "norm.weight"

        # Block layer mappings
        block_match = re.match(r"encoder\.block\.(\d+)\.layer\.(\d+)\.(.+)", original_key)
        if block_match:
            block_num = block_match.group(1)
            layer_type = int(block_match.group(2))
            rest = block_match.group(3)

            # self-attn layer（layer.0）
            if layer_type == 0:
                if "SelfAttention" in rest:
                    attn_part = rest.split(".")[1]
                    if attn_part in ["q", "k", "v", "o"]:
                        return f"blocks.{block_num}.attn.{attn_part}.weight"
                    elif attn_part == "relative_attention_bias":
                        return f"blocks.{block_num}.pos_embedding.embedding.weight"
                elif rest == "layer_norm.weight":
                    return f"blocks.{block_num}.norm1.weight"

            # FFN Layer（layer.1）
            elif layer_type == 1:
                if "DenseReluDense" in rest:
                    parts = rest.split(".")
                    if parts[1] == "wi_0":
                        return f"blocks.{block_num}.ffn.gate.0.weight"
                    elif parts[1] == "wi_1":
                        return f"blocks.{block_num}.ffn.fc1.weight"
                    elif parts[1] == "wo":
                        return f"blocks.{block_num}.ffn.fc2.weight"
                elif rest == "layer_norm.weight":
                    return f"blocks.{block_num}.norm2.weight"

        return None

    new_state_dict = {}
    unmapped_keys = []

    for key, value in state_dict.items():
        new_key = execute_mapping(key)
        if new_key:
            new_state_dict[new_key] = value
        else:
            unmapped_keys.append(key)

    print(f"Unmapped keys (usually safe to ignore): {unmapped_keys}")
    del state_dict
    return new_state_dict

def umt5_keys_mapping_kijai(state_dict):
    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = key.replace("attention.", "attn.")
        new_key = new_key.replace("final_norm.weight", "norm.weight")
        new_state_dict[new_key] = value
    del state_dict
    return new_state_dict

def umt5_keys_mapping(state_dict):
    if 'blocks.0.attn.k.weight' in state_dict:
        print("loading kijai warpper umt5 safetensors model...")
        return umt5_keys_mapping_kijai(state_dict)
    else:
        print("loading comfyui repacked umt5 safetensors model...")
        return umt5_keys_mapping_comfy(state_dict)

# We can load T5 a lot faster by copying some code so we can construct the model
# inside an init_empty_weights() context.

def _t5(name,
        encoder_only=False,
        decoder_only=False,
        return_tokenizer=False,
        tokenizer_kwargs={},
        dtype=torch.float32,
        device='cpu',
        **kwargs):
    # sanity check
    assert not (encoder_only and decoder_only)

    # params
    if encoder_only:
        model_cls = T5Encoder
        kwargs['vocab'] = kwargs.pop('vocab_size')
        kwargs['num_layers'] = kwargs.pop('encoder_layers')
        _ = kwargs.pop('decoder_layers')
    elif decoder_only:
        model_cls = T5Decoder
        kwargs['vocab'] = kwargs.pop('vocab_size')
        kwargs['num_layers'] = kwargs.pop('decoder_layers')
        _ = kwargs.pop('encoder_layers')
    else:
        model_cls = T5Model

    # init model
    with torch.device(device):
        model = model_cls(**kwargs)

    # init tokenizer
    if return_tokenizer:
        tokenizer = HuggingfaceTokenizer(f'google/{name}', **tokenizer_kwargs)
        return model, tokenizer
    else:
        return model


def umt5_xxl(**kwargs):
    cfg = dict(
        vocab_size=256384,
        dim=4096,
        dim_attn=4096,
        dim_ffn=10240,
        num_heads=64,
        encoder_layers=24,
        decoder_layers=24,
        num_buckets=32,
        shared_pos=False,
        dropout=0.1)
    cfg.update(**kwargs)
    return _t5('umt5-xxl', **cfg)


class T5EncoderModel:

    def __init__(
        self,
        text_len,
        dtype=torch.bfloat16,
        device=torch.cuda.current_device(),
        checkpoint_path=None,
        tokenizer_path=None,
        shard_fn=None,
    ):
        self.text_len = text_len
        self.dtype = dtype
        self.device = device
        self.checkpoint_path = checkpoint_path
        self.tokenizer_path = tokenizer_path

        # init model
        with init_empty_weights():
            model = umt5_xxl(
                encoder_only=True,
                return_tokenizer=False,
                dtype=dtype,
                device=device).eval().requires_grad_(False)

        if checkpoint_path.endswith('.safetensors'):
            state_dict = load_file(checkpoint_path, device='cpu')
            state_dict = umt5_keys_mapping(state_dict)
        else:
            state_dict = torch.load(checkpoint_path, map_location='cpu')

        model.load_state_dict(state_dict, assign=True)
        self.model = model
        if shard_fn is not None:
            self.model = shard_fn(self.model, sync_module_states=False)
        else:
            self.model.to(self.device)
        # init tokenizer
        self.tokenizer = HuggingfaceTokenizer(
            name=tokenizer_path, seq_len=text_len, clean='whitespace')

    def __call__(self, texts, device):
        ids, mask = self.tokenizer(
            texts, return_mask=True, add_special_tokens=True)
        ids = ids.to(device)
        mask = mask.to(device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        context = self.model(ids, mask)
        return [u[:v] for u, v in zip(context, seq_lens)]


class WanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm,
                                          eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                                      num_heads,
                                                                      (-1, -1),
                                                                      qk_norm,
                                                                      eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        e = (self.modulation + e).chunk(6, dim=1)

        # self-attention
        y = self.self_attn(
            self.norm1(x) * (1 + e[1]) + e[0], seq_lens, grid_sizes,
            freqs)
        x = x + y * e[2]

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, context_lens, e):
            x = x + self.cross_attn(self.norm3(x), context, context_lens)
            y = self.ffn(self.norm2(x) * (1 + e[4]) + e[3])
            x = x + y * e[5]
            return x

        x = cross_attn_ffn(x, context, context_lens, e)
        return x



class Head(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, C]
        """
        with torch.autocast('cuda', dtype=torch.float32):
            e = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
            x = (self.head(self.norm(x) * (1 + e[1]) + e[0]))
        return x


# Patch these to remove some forced casting to float32, saving memory.
wan.modules.model.WanAttentionBlock = WanAttentionBlock
wan.modules.model.Head = Head


class WanControlPipeline(BasePipeline):
    name = 'wan'
    framerate = 16
    checkpointable_layers = ['TransformerLayer']
    adapter_target_modules = ['WanAttentionBlock']

    def __init__(self, config):
        self.config = config
        self.model_config = self.config['model']
        self.offloader = ModelOffloader('dummy', [], 0, 0, True, torch.device('cuda'), False, debug=False)
        ckpt_dir = self.model_config['ckpt_path']
        dtype = self.model_config['dtype']

        # SkyReels V2 uses 24 FPS. There seems to be no better way to autodetect this.
        if 'skyreels' in Path(ckpt_dir).name.lower():
            skyreels = True
            self.framerate = 24
            # FPS is different so make sure to use a new cache dir
            self.name = 'skyreels_v2'
        else:
            skyreels = False

        self.original_model_config_path = os.path.join(ckpt_dir, 'config.json')
        with open(self.original_model_config_path) as f:
            json_config = json.load(f)
        self.i2v = (json_config['model_type'] == 'i2v')
        self.flf2v = (json_config['model_type'] == 'flf2v')
        self.is_vace = (json_config['model_type'] == 'vace')
        if self.i2v:
            if skyreels:
                self.name = 'skyreels_v2_i2v'
            else:
                self.name = 'wan_i2v'
        if self.flf2v:
            assert not skyreels
            self.name = 'wan_flf2v'
        model_dim = json_config['dim']
        if not self.i2v and model_dim == 1536:
            wan_config = wan_configs.t2v_1_3B
        elif self.i2v and model_dim == 1536: # There is no official i2v 1.3b model, but there is https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-InP
            # This is a hack,
            wan_config = wan_configs.t2v_1_3B
            # The following lines are taken from https://github.com/Wan-Video/Wan2.1/blob/main/wan/configs/wan_i2v_14B.py
            wan_config.clip_model = 'clip_xlm_roberta_vit_h_14'
            wan_config.clip_dtype = torch.float16
            wan_config.clip_checkpoint = 'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth'
            wan_config.clip_tokenizer = 'xlm-roberta-large'
        elif self.i2v and model_dim == 5120:
            wan_config = wan_configs.i2v_14B
        elif self.flf2v and model_dim == 5120:
            wan_config = wan_configs.flf2v_14B
        elif not self.i2v and model_dim == 5120:
            wan_config = wan_configs.t2v_14B
        elif self.is_vace and model_dim == 5120:
            wan_config = wan_configs.t2v_14B
        else:
            raise RuntimeError(f'Could not autodetect model variant. model_dim={model_dim}, i2v={self.i2v}, flf2v={self.flf2v}')

        # This is the outermost class, which isn't a nn.Module
        t5_model_path = self.model_config['llm_path'] if self.model_config.get('llm_path', None) else os.path.join(ckpt_dir, wan_config.t5_checkpoint)
        self.text_encoder = T5EncoderModel(
            text_len=wan_config.text_len,
            dtype=dtype,
            device='cpu',
            checkpoint_path=t5_model_path,
            tokenizer_path=os.path.join(ckpt_dir, wan_config.t5_tokenizer),
            shard_fn=None,
        )

        # Same here, this isn't a nn.Module.
        # TODO: by default the VAE is float32, and therefore so are the latents. Do we want to change that?
        self.vae = WanVAE(
            vae_pth=os.path.join(ckpt_dir, wan_config.vae_checkpoint),
            device='cpu',
        )
        # These need to be on the device the VAE will be moved to during caching.
        self.vae.mean = self.vae.mean.to('cuda')
        self.vae.std = self.vae.std.to('cuda')
        self.vae.scale = [self.vae.mean, 1.0 / self.vae.std]

        # CLIP model is always initialized now, as it's needed for reference image conditioning
        self.clip = CLIPModel(
            dtype=torch.float32, # <--- Force CLIP to use float32
            device='cpu',
            checkpoint_path=os.path.join(ckpt_dir, wan_config.clip_checkpoint),
            tokenizer_path=os.path.join(ckpt_dir, wan_config.clip_tokenizer)
        )

    # delay loading transformer to save RAM
    def load_diffusion_model(self):
        dtype = self.model_config['dtype']
        transformer_dtype = self.model_config.get('transformer_dtype', dtype)

        if transformer_path := self.model_config.get('transformer_path', None):
            # self.transformer = WanModelFromSafetensors.from_pretrained(
            #     transformer_path,
            #     self.original_model_config_path,
            #     torch_dtype=dtype,
            #     transformer_dtype=transformer_dtype,
            # )
            
            ckpt_path = Path(self.model_config['ckpt_path'])
            with init_empty_weights():
                self.transformer = WanControlModel.from_config(ckpt_path / 'config.json')
            state_dict = {}
            with safetensors.safe_open(transformer_path, framework="pt", device="cpu") as f:
                for key in f.keys():
                    state_dict[key] = f.get_tensor(key)
            for name, param in self.transformer.named_parameters():
                dtype_to_use = dtype if any(keyword in name for keyword in KEEP_IN_HIGH_PRECISION) else transformer_dtype
                set_module_tensor_to_device(self.transformer, name, device='cpu', dtype=dtype_to_use, value=state_dict[name])
        else:
            ckpt_path = Path(self.model_config['ckpt_path'])
            with init_empty_weights():
                self.transformer = WanControlModel.from_config(ckpt_path / 'config.json')
            state_dict = {}
            for shard in ckpt_path.glob('*.safetensors'):
                with safetensors.safe_open(shard, framework="pt", device="cpu") as f:
                    for key in f.keys():
                        state_dict[key] = f.get_tensor(key)
            with safetensors.safe_open("/GPFS/xy/code/_train/diffusion-pipe/tmp/ref_conv.safetensors", framework="pt", device="cpu") as f:
                for key in f.keys():
                    state_dict[key] = f.get_tensor(key)
            for name, param in self.transformer.named_parameters():
                dtype_to_use = dtype if any(keyword in name for keyword in KEEP_IN_HIGH_PRECISION) else transformer_dtype
                set_module_tensor_to_device(self.transformer, name, device='cpu', dtype=dtype_to_use, value=state_dict[name])

        self.transformer.train()
        # We'll need the original parameter name for saving, and the name changes once we wrap modules for pipeline parallelism,
        # so store it in an attribute here. Same thing below if we're training a lora and creating lora weights.
        for name, p in self.transformer.named_parameters():
            p.original_name = name

    def __getattr__(self, name):
        return getattr(self.diffusers_pipeline, name)

    def get_vae(self):
        # Return the actual VAE nn.Module
        return self.vae.model

    def get_clip_model(self):
        # Return the actual CLIP nn.Module
        return self.clip.model

    def get_text_encoders(self):
        # Return the inner nn.Module
        return [self.text_encoder.model]

    def save_adapter(self, save_dir, peft_state_dict):
        self.peft_config.save_pretrained(save_dir)
        # ComfyUI format.
        peft_state_dict = {'diffusion_model.'+k: v for k, v in peft_state_dict.items()}
        safetensors.torch.save_file(peft_state_dict, save_dir / 'adapter_model.safetensors', metadata={'format': 'pt'})

    def save_model(self, save_dir, diffusers_sd):
        
        safetensors.torch.save_file(diffusers_sd, save_dir / 'model.safetensors', metadata={"format": "pt"})
        

    def get_preprocess_media_file_fn(self):
        def preprocess_media_file(file_path, mask_path, size_bucket):
            # size_bucket is (width, height, frames)
            target_w, target_h, target_f = size_bucket

            transform = T.Compose([
                T.Resize((target_h, target_w), interpolation=T.InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize([0.5], [0.5]) # Normalize to [-1, 1]
            ])

            if target_f > 1: # Handle video
                video_frames = []
                try:
                    reader = imageio.v3.get_reader(file_path)
                    for i, frame in enumerate(reader):
                        if i >= target_f: break # Limit to target_f frames
                        pil_frame = Image.fromarray(frame).convert("RGB")
                        video_frames.append((transform(pil_frame), None))
                except Exception as e:
                    logger.warning(f"Could not load video {file_path}: {e}")
                    return [] # Return empty if loading fails
                return video_frames
            else: # Handle image
                try:
                    pil_img = Image.open(file_path).convert("RGB")
                    return [(transform(pil_img), None)]
                except Exception as e:
                    logger.warning(f"Could not load image {file_path}: {e}")
                    return [] # Return empty if loading fails
        return preprocess_media_file


    def prepare_inputs(self, inputs, timestep_quantile=None):
        # # GT latents
        # latents = inputs['latents'].float()

        # # Text conditioning
        # text_embeds = inputs['text_embeds']
        # text_seq_lens = inputs['text_seq_lens']
        # # pooled_embeds = inputs['pooled_embeds'] # Currently None from T5

        # # Reference image conditioning
        # clip_context = inputs['clip_context']
        # y_condition = inputs['y_condition'] # This is the concatenated mask+ref_latents
        img = inputs['image']
        ref_img = inputs['ref_image']
        image_mask = inputs['image_mask']
        ids = inputs['ids']
        mask = inputs['mask']

        bs, channels, h, w = img.shape
        # bs = 1

        # Timestep sampling logic (remains largely the same)
        timestep_sample_method = self.model_config.get('timestep_sample_method', 'logit_normal')

        if timestep_sample_method == 'logit_normal':
            dist = torch.distributions.normal.Normal(0, 1)
        elif timestep_sample_method == 'uniform':
            dist = torch.distributions.uniform.Uniform(0, 1)
        else:
            raise NotImplementedError()

        if timestep_quantile is not None:
            t = dist.icdf(torch.full((bs,), timestep_quantile, device=img.device))
        else:
            t = dist.sample((bs,)).to(img.device)

        if timestep_sample_method == 'logit_normal':
            sigmoid_scale = self.model_config.get('sigmoid_scale', 1.0)
            t = t * sigmoid_scale
            t = torch.sigmoid(t)

        if shift := self.model_config.get('shift', None):
            t = (t * shift) / (1 + (shift - 1) * t)


        # timestep input to model needs to be in range [0, 1000]
        t = t

        # Align with InitialLayer's expected inputs:
        # x: noisy_latents (x_t)
        # y: y_condition (mask + ref_latents from reference image processing)
        # t: t (timestep)
        # context: text_embeds
        # text_seq_lens: text_seq_lens
        # clip_fea: clip_context

        return (
            (img, ref_img, image_mask, ids, mask, t),
            (t, None), # label (mask is None for GT, or handle if needed)
        )

    # Default loss_fn. MSE between output and target, with mask support.
    def get_loss_fn(self):
        def loss_fn(t_output, label):
            _, mask = label
            output, target = t_output
            with torch.autocast('cuda', enabled=False):
                output = output.to(torch.float32)
                target = target.to(output.device, torch.float32)
                loss = F.mse_loss(output, target, reduction='none')
                # empty tensor means no masking
                if mask.numel() > 0:
                    mask = mask.to(output.device, torch.float32)
                    loss *= mask
                loss = loss.mean()
            return loss
        return loss_fn
    
    def _partition_layers(self):
        # 自定义层划分逻辑
        # 返回一个列表，表示每个阶段的层索引范围
        partitions = [(0, 11), (11, 52)]  # 前10层放在阶段0，剩下的层放在阶段1
        return partitions
    
    def to_layers(self):
        transformer = self.transformer
        
        layers = [FeatureComputationStage(transformer, self.vae , self.text_encoder, self.clip),InitialLayer(transformer)]
        for i, block in enumerate(transformer.blocks):
            layers.append(TransformerLayer(block, i, self.offloader))
        layers.append(FinalLayer(transformer))
        return layers

    def enable_block_swap(self, blocks_to_swap):
        transformer = self.transformer
        blocks = transformer.blocks
        num_blocks = len(blocks)
        assert (
            blocks_to_swap <= num_blocks - 2
        ), f'Cannot swap more than {num_blocks - 2} blocks. Requested {blocks_to_swap} blocks to swap.'
        self.offloader = ModelOffloader(
            'TransformerBlock', blocks, num_blocks, blocks_to_swap, True, torch.device('cuda'), self.config['reentrant_activation_checkpointing']
        )
        transformer.blocks = None
        transformer.to('cuda')
        transformer.blocks = blocks
        self.prepare_block_swap_training()
        print(f'Block swap enabled. Swapping {blocks_to_swap} blocks out of {num_blocks} blocks.')

    def prepare_block_swap_training(self):
        self.offloader.enable_block_swap()
        self.offloader.set_forward_only(False)
        self.offloader.prepare_block_devices_before_forward()

    def prepare_block_swap_inference(self, disable_block_swap=False):
        if disable_block_swap:
            self.offloader.disable_block_swap()
        self.offloader.set_forward_only(True)
        self.offloader.prepare_block_devices_before_forward()

class FeatureComputationStage(torch.nn.Module):
    """特征计算阶段，作为PipelineModule的第一阶段"""
    def __init__(self, model, vae, t5, clip):
        super().__init__()
        
        
        self.model = [model]
        # 初始化并冻结VAE
        self.vae = vae
        for param in self.vae.model.parameters():
            param.requires_grad = False
        self.vae.model.eval()
        
        # 初始化并冻结T5
        self.t5 = t5
        for param in self.t5.model.parameters():
            param.requires_grad = False
        self.t5.model.eval()
        
        # 初始化并冻结clip
        self.clip = clip
        for param in self.clip.model.parameters():
            param.requires_grad = False
        self.clip.model.eval()
        
        # 将模型移动到GPU（在deepspeed初始化时会重新分配）
        self.vae.model = self.vae.model.to("cuda")
        self.t5.model = self.t5.model.to("cuda")
        self.clip.model = self.clip.model.to("cuda")
        
    def forward(self, data):
        # 分离输入数据
        frames, ref_frames, image_masks, ids, mask, t = data
        frames = frames.unsqueeze(2)
        image_masks = image_masks.unsqueeze(2)
        # input_ref_images = [ref_frames[0][0],ref_frames[0][1]]
    
        p = next(self.t5.model.parameters())
        ids = ids.to(p.device)
        mask = mask.to(p.device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        with torch.autocast(device_type=p.device.type, dtype=p.dtype):
            text_embeddings = self.t5.model(ids.squeeze(1), mask.squeeze(1))
        
        ############################################################################################
        # bs, _, _, h, w = frames.shape
        # F = 81
        # frames = torch.concat([frames]*F, dim=2)
        # ref_frames = torch.concat([ref_frames, torch.zeros(bs, 3, F - 1, h, w).to(p.device, p.dtype)], dim=2)
        ############################################################################################
        
        latents = self.vae.model.encode(frames, self.vae.scale)
        ret = {'latents': latents, 'text_embeddings': text_embeddings, 'seq_lens': seq_lens}
    
        context = text_embeddings
        text_seq_lens = seq_lens
        
        
        ##########################################################################################################################
        bs,_,num_frames,h,w = frames.shape
        # src_video = torch.zeros((bs, 3, num_frames, h, w),device=p.device)
        src_video = frames.clone()
        src_video[image_masks>0] = 0.5
        # src_mask = torch.ones_like(src_video, device=p.device)
        src_mask = image_masks

        masks = torch.where(src_mask > 0.5, 1.0, 0.0)
        _masks = torch.where(src_mask < 0.5, 1.0, 0.0)
        masked_src_video = src_video*_masks
        src_latent = self.vae.model.encode(masked_src_video, self.vae.scale)
        
        latent_size = src_latent.size()
        target_size = latent_size[2:]
        mask_resized = F.interpolate(
            _masks[:, :, 0:1, :, :],
            size=target_size,
            mode='trilinear',
            align_corners=False
        )
        mask_resized = torch.cat([mask_resized,mask_resized[:,:1]],dim=1)
        
        cond_latents = torch.cat((mask_resized, src_latent), dim=1)  #[bs, 20, num_frames, 104, 60])


        tensors = torch.split(ref_frames, 1, dim=1)
        tensors = [tensor.squeeze(1) for tensor in tensors]
        ref_nums = len(tensors)
        total_tensors = torch.cat(tensors)
        total_latent = self.vae.model.encode(total_tensors, self.vae.scale)
        sp_num = total_latent.shape[0]//ref_nums
        ref_latents = total_latent.split(sp_num, dim=0)
        # ref_latents = [tensor.unsqueeze(1) for tensor in ref_latents]
        ref_image_latentes = torch.cat([*ref_latents], dim=2)
        ref_image_latentes = ref_image_latentes[:,:,0]
        
        ##########################################################################################################################
        x_0 = torch.randn_like(latents)
        t_expanded = t.view(-1, 1, 1, 1, 1)
        x_t = (1 - t_expanded) * latents + t_expanded * x_0
        target = x_0 - latents
        
        t = t*1000
        ##########################################################################################################################
        clip_context = self.clip.visual(total_tensors.to(p.device, p.dtype))          
        ##########################################################################################################################
        # print(x_t.shape,z.shape,target.shape)
        return x_t, target, context, text_seq_lens, t, cond_latents, ref_image_latentes, clip_context


class InitialLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.patch_embedding = model.patch_embedding
        self.time_embedding = model.time_embedding
        self.text_embedding = model.text_embedding
        self.time_projection = model.time_projection
        self.ref_conv = model.ref_conv
        self.i2v = (model.model_type == 'i2v')
        self.flf2v = (model.model_type == 'flf2v')
        if self.i2v or self.flf2v:
            self.img_emb = model.img_emb
        self.model = [model]
        
        # for param in self.time_embedding.parameters():
        #     param.requires_grad = False
        # self.time_embedding.eval()
        # for param in self.patch_embedding.parameters():
        #     param.requires_grad = False
        # self.patch_embedding.eval()
        # for param in self.text_embedding.parameters():
        #     param.requires_grad = False
        # self.text_embedding.eval()
        # for param in self.time_projection.parameters():
        #     param.requires_grad = False
        # self.time_projection.eval()

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        for item in inputs:
            if torch.is_floating_point(item):
                item.requires_grad_(True)

        # Unpack inputs according to prepare_inputs order
        x, target, context, text_seq_lens, t, cond_latents, ref_image_latentes, clip_fea = inputs
        bs, channels, f, h, w = x.shape
        
        target_shape = (16,  1, w, h)
        # target_shape = (self.vae.latent_channels, (num_frames - 1) // self.vae.temporal_compression_ratio + 1, width // self.vae.spatial_compression_ratio, height // self.vae.spatial_compression_ratio)
        seq_len = math.ceil((target_shape[2] * target_shape[3]) / (2 * 2) * target_shape[1]) 
        # seq_len = math.ceil((target_shape[2] * target_shape[3]) / (self.transformer.config.patch_size[1] * self.transformer.config.patch_size[2]) * target_shape[1]) 
        
        
        x = [x[i:i+1] for i in range(bs)]
        y = [cond_latents[i:i+1] for i in range(bs)]
        if y is not None:
            x = [torch.cat([u, v], dim=1) for u, v in zip(x, y)]
        # embeddings
        x = [self.patch_embedding(u) for u in x] # <--- Removed .unsqueeze(0)
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        
        full_ref = self.ref_conv(ref_image_latentes).flatten(2).transpose(1, 2)
        grid_sizes = torch.stack([torch.tensor([u[0] + 1, u[1], u[2]]) for u in grid_sizes]).to(grid_sizes.device)
        seq_len += full_ref.size(1)
        x = [torch.concat([_full_ref.unsqueeze(0), u], dim=1) for _full_ref, u in zip(full_ref, x)]
        if t.dim() != 1 and t.size(1) < seq_len:
            pad_size = seq_len - t.size(1)
            last_elements = t[:, -1].unsqueeze(1)
            padding = last_elements.repeat(1, pad_size)
            t = torch.cat([padding, t], dim=1)
                
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)

        # seq_len = seq_lens.max()
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])

        # time embeddings
        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t).to(x.device, torch.float32))
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))

        # context
        # context_lens is not directly used here, but passed through
        context_lens = text_seq_lens # Use text_seq_lens for context_lens
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))

        # CLIP conditioning
        if clip_fea is not None and clip_fea.numel() > 0: # Check if clip_fea is not empty
            if self.flf2v:
                self.img_emb.emb_pos.data = self.img_emb.emb_pos.data.to(clip_fea.device, torch.float32)
                clip_fea = clip_fea.view(-1, 257, 1280)
            context_clip = self.img_emb(clip_fea)  # bs x 257 (x2) x dim
            context = torch.concat([context_clip, context], dim=1)

        # pipeline parallelism needs everything on the GPU
        seq_lens = seq_lens.to(x.device)
        grid_sizes = grid_sizes.to(x.device)
        self.freqs = self.freqs.to(x.device) # <--- Add this line

        return make_contiguous(x, e, e0, seq_lens, grid_sizes, self.freqs, context, target, full_ref)
        # return  x, e, e0, seq_lens, grid_sizes, self.freqs, context, target, c, []

class TransformerLayer(nn.Module):
    def __init__(self, block, block_idx, offloader):
        super().__init__()
        self.block = block
        self.ds_block_idx = block_idx
        self.offloader = offloader
        
        # for param in self.block.parameters():
        #     param.requires_grad = False
        # self.block.eval()

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x, e, e0, seq_lens, grid_sizes, freqs, context, target, full_ref = inputs
        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=freqs,
            context=context,
            context_lens=None)
        self.offloader.wait_for_block(self.ds_block_idx)
        x = self.block(x, **kwargs)
        self.offloader.submit_move_blocks_forward(self.ds_block_idx)

        return make_contiguous(x, e, e0, seq_lens, grid_sizes, freqs, context, target, full_ref)


class FinalLayer(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.head = model.head
        self.model = [model]
        # for param in self.head.parameters():
        #     param.requires_grad = False
        # self.head.eval()

    def __getattr__(self, name):
        return getattr(self.model[0], name)

    @torch.autocast('cuda', dtype=AUTOCAST_DTYPE)
    def forward(self, inputs):
        x, e, e0, seq_lens, grid_sizes, freqs, context, target, full_ref = inputs
        x = self.head(x, e)
        
        ################################################################################################
        full_ref_length = full_ref.size(1)
        x = x[:, full_ref_length:]
        grid_sizes = torch.stack([torch.tensor([u[0] - 1, u[1], u[2]]) for u in grid_sizes]).to(grid_sizes.device)
        ################################################################################################
            
        x = self.unpatchify(x, grid_sizes)
        x = torch.stack(x, dim=0)
        return x, target