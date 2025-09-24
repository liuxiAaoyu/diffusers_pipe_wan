import sys
import os.path
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.abspath(os.path.dirname(__file__)), '../submodules/Wan2_1'))

from pathlib import Path
import os.path
import random
from collections import defaultdict
import math
import os
import hashlib
import json
import re
import cv2

import numpy as np
import torch
from deepspeed.utils.logging import logger
from deepspeed import comm as dist
import datasets
from datasets.fingerprint import Hasher
from PIL import Image, ImageOps
import imageio
import multiprocess as mp
from torchvision import transforms
from torchvision.transforms.functional import crop
import torchvision.transforms.functional as TF
import torch.nn.functional as F
from wan.modules.tokenizers import HuggingfaceTokenizer

from utils.common import is_main_process, VIDEO_EXTENSIONS, round_to_nearest_multiple


DEBUG = False
IMAGE_SIZE_ROUND_TO_MULTIPLE = 32
NUM_PROC = min(8, os.cpu_count())


def shuffle_with_seed(l, seed=None):
    rng_state = random.getstate()
    random.seed(seed)
    random.shuffle(l)
    random.setstate(rng_state)

    
        
class ImageSizeSampler(torch.utils.data.Sampler):
    def __init__(self, json_mapping, ratio_dict, batch_size, seed = 0):
        self.json_mapping = json_mapping
        self.batch_size = batch_size
        
        self.size_name = 'target_img_size'

        # Create a list of indices for each image size
        self.indices_by_size = {}
        random.seed(seed)
        
        for idx,  values in enumerate(json_mapping):
            h,w = values[self.size_name]
            try:
                size_ratio = h/w
            except:
                continue
            target_size = self.find_nearest_ratio(ratio_dict, size_ratio)
    
            if target_size not in self.indices_by_size:
                self.indices_by_size[target_size] = []
            self.indices_by_size[target_size].append(idx)
        # Calculate the number of batches
        self.num_batches = sum(len(indices) // batch_size for indices in self.indices_by_size.values())

    def find_nearest_ratio(self, ratios_dict, target_ratio):
        # Calculate absolute differences between target ratio and ratios in the dictionary
        differences = {key: abs(value - target_ratio) for key, value in ratios_dict.items()}
        
        # Find the key with the minimum difference
        nearest_ratio_key = min(differences, key=differences.get)
        return nearest_ratio_key
    
    def __iter__(self):
        # Shuffle indices within each image size
        for indices in self.indices_by_size.values():
            random.shuffle(indices)

        # Create batches
        batches = []
        for indices in self.indices_by_size.values():
            drop_last = len(indices) // self.batch_size * self.batch_size # adding drop last to aviod the additional images of each type of size
            for i in range(0, drop_last, self.batch_size):
                if len(indices[i:i+self.batch_size]) == self.batch_size:
                    batches.append(indices[i:i+self.batch_size])
        # Shuffle batches
        random.shuffle(batches)
        # Yield indices in each batch
        for batch_indices in batches:
            yield from batch_indices

    def __len__(self):
        return self.num_batches

class AspectRatioMyDataset(torch.utils.data.Dataset):
    def __init__(self, items_data, size=768, aspect_ratio={}, reslution=1024):
        super().__init__()
        self.size_bucket = aspect_ratio
        self.bucket_ratio = {k: v[1]/v[0] for k,v in self.size_bucket.items()}
        self.size = size
        self.items_data = items_data
        
        self.img_dir = {
                        'ShareGPT':'/GPFS/data/ShareGPT-4o-Image',
                        'X2I-subject':'/GPFS/taoyunkang/DreamO/datasets',
                    }
        self.image_transforms = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )
        self.conditioning_image_transforms = transforms.Compose(
            [
                transforms.ToTensor(),
            ]
        )
        null_str_emb = torch.load('/GPFS/xy/code/null_str_t5_clip.pt',weights_only=True)
        self.null_prompt_embeds = null_str_emb['prompt_embeds']
        self.null_pooled_prompt_embeds = null_str_emb['pooled_prompt_embeds']
        self.reslution = 1024
        self.t5_tokenizer = HuggingfaceTokenizer(
                    name='/GPFS/huggingface/hub/models--MAGREF-Video--MAGREF/snapshots/5e519b1b43def948c14d329d39f6a8359c8063c6/google/umt5-xxl', seq_len=512, clean='whitespace')
        self.json_mapping = items_data


    def find_nearest_ratio(self, ratios_dict, target_ratio):
        bucket_ratio = {k: v[1]/v[0] for k,v in ratios_dict.items()}
        # Calculate absolute differences between target ratio and ratios in the dictionary
        differences = {key: abs(value - target_ratio) for key, value in bucket_ratio.items()}
        # Find the key with the minimum difference
        nearest_ratio_key = min(differences, key=differences.get)
        return nearest_ratio_key
    
    def iter_find_nearest_ratio(self, ratios_dict, target_ratio):
        # Calculate absolute differences between target ratio and ratios in the dictionary
        differences = {key: abs(value - target_ratio) for key, value in ratios_dict.items()}
        
        # Find the key with the minimum difference
        nearest_ratio_key = min(differences, key=differences.get)
        return nearest_ratio_key
    
    def post_init(self, data_parallel_rank, data_parallel_world_size, per_device_batch_size, gradient_accumulation_steps, per_device_batch_size_image):
        self.data_parallel_rank = data_parallel_rank
        self.data_parallel_world_size = data_parallel_world_size
        self.batch_size = per_device_batch_size * gradient_accumulation_steps
        self.batch_size_image = per_device_batch_size_image * gradient_accumulation_steps
        self.global_batch_size = self.data_parallel_world_size * self.batch_size
        self.global_batch_size_image = self.data_parallel_world_size * self.batch_size_image

        # group same size_bucket together
        self.buckets = []
        
        self.tmp_buckets = {}
        for idx, values in enumerate(self.json_mapping):
            h,w = values['target_img_size']
            try:
                size_ratio = h/w
            except:
                continue
            target_size = self.iter_find_nearest_ratio(self.bucket_ratio, size_ratio)
            if target_size not in self.tmp_buckets:
                self.tmp_buckets[target_size] = []
            self.tmp_buckets[target_size].append(idx)
        
        for i in self.tmp_buckets:
            self.buckets.append(self.tmp_buckets[i])
            
        self.batches = []
        for indices in self.tmp_buckets.values():
            drop_last = len(indices) // self.batch_size * self.batch_size # adding drop last to aviod the additional images of each type of size
            for i in range(0, drop_last, self.batch_size):
                if len(indices[i:i+self.batch_size]) == self.batch_size:
                    self.batches.append(indices[i:i+self.batch_size])
        print(len(self.batches))
        # random.seed(0)
        random.seed(self.data_parallel_rank)
        random.shuffle(self.batches)
            
    def __len__(self):
        return len(self.batches)
    
    def get_random(self ):
        idx = random.randint(0,len(self.items_data))
        return self.__getitem__(idx)
    
    def getitem(self, index):
        try:        
            subitem = self.items_data[index]
            subitem['target_img_size'][0], subitem['target_img_size'][1] = subitem['target_img_size'][1], subitem['target_img_size'][0]
            date_base = self.img_dir[subitem['type']]
            try:
                text = self.items_data[index]["instruction"]
                pattern = re.compile(r"<img><\|image_(?P<id>[1-9]|10)\|></img>")
                text = pattern.sub(lambda m: f"ref#{m.group('id')}", text)
            except:
                import traceback
                print(traceback.format_exc())

            if random.random()> 0.9:
                text = ''
            try:
                    instance_image = Image.open(os.path.join(date_base, subitem['output_image'])).convert("RGB")
            except:
                try:
                    instance_image = Image.fromarray(cv2.imread(os.path.join(date_base, subitem['output_image']))[:,:,::-1]).convert("RGB")
                except:
                    t_h,t_w = subitem['target_img_size']
                    instance_image = Image.fromarray(np.zeros([t_h,t_w,3],np.uint8)).convert("RGB") 
                    text = 'a solid black image'
                    import traceback
                    print(os.path.join(date_base, subitem['output_image']))
                    print(index, self.items_data[index])
                    print(traceback.format_exc())

            # text = self.get_prompt(subitem)#subitem["prompt"]
            ids, mask = self.t5_tokenizer(text, return_mask=True, add_special_tokens=True)
            
            tar_w, tar_h = instance_image.size
            size_ratio = tar_w / tar_h
            target_size_type = self.find_nearest_ratio(self.size_bucket, size_ratio)
            W, H = self.size_bucket[target_size_type]
            
            if not instance_image.mode == "RGB":
                instance_image = instance_image.convert("RGB")

            if H/W > tar_h /tar_w:
                instance_image = instance_image.resize((int(H/(tar_h /tar_w*W)*W) + 1,   H))
            else:
                instance_image = instance_image.resize((W,  int(W/(tar_w /tar_h*H)*H) + 1))

            # center Crop
            y1 = np.max([(instance_image.size[0] -  W) //2 -1,0])
            x1 = np.max([(instance_image.size[1] -  H) //2 -1,0])
            instance_image = crop(instance_image, x1, y1, H,W)
                
            ############################################################################################################
            def resize_and_pad(pil_img: Image.Image, target_height: int, target_width: int):
                    
                    if pil_img.mode == 'RGBA':
                        # Convert transparent background to white using the alpha channel as a mask
                        background = Image.new("RGB", pil_img.size, (255, 255, 255))
                        background.paste(pil_img, mask=pil_img.split()[3])  # 用 alpha 作为 mask
                        img = background
                    else:
                        img = pil_img.convert("RGB")

                    # Resize while preserving aspect ratio
                    img_ratio = img.width / img.height
                    target_ratio = target_width / target_height

                    if img_ratio > target_ratio:
                        new_w = target_width
                        new_h = int(new_w / img_ratio)
                    else:
                        new_h = target_height
                        new_w = int(new_h * img_ratio)

                    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)

                    # Compute padding dimensions
                    pad_w = target_width - new_w
                    pad_h = target_height - new_h
                    padding = (
                        pad_w // 2,
                        pad_h // 2,
                        pad_w - pad_w // 2,
                        pad_h - pad_h // 2,
                    )

                    # Apply padding to both image and mask
                    img = ImageOps.expand(img, padding, fill=(255, 255, 255)) # pad with white
                    mask = Image.new("L", (new_w, new_h), color=1)  # valid region = 1
                    mask = ImageOps.expand(mask, padding, fill=0)   # padded region = 0

                    # # Convert to tensors
                    # np_img = np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)  # (3, H, W)
                    # np_mask = np.asarray(mask, dtype=np.uint8)  # (H, W)
                    # return torch.from_numpy(np_img), torch.from_numpy(np_mask)
                    return img, mask
            # instance_image,_ = resize_and_pad(instance_image, 480, 832)
            try:
                # pose_img = Image.open(os.path.join(self.cond_pose_path[_type],self.items_data[index]['pose'])).convert("RGB")
                subject_imgs = []
                for subject_img in subitem["input_images"]:
                    
                    try:
                        subject_imgs.append(Image.open(os.path.join(date_base, subject_img)).convert("RGB"))
                    except:
                        subject_imgs.append( (Image.fromarray(os.path.join(date_base, subject_img))[:,:,::-1]).convert("RGB") )
                _w,_h = instance_image.size
                image_size = [_h, _w]
                ref_tensors = []
                for subject_img in subject_imgs:
                    ref_img = subject_img
                    ref_img = TF.to_tensor(ref_img).sub_(0.5).div_(
                        0.5).unsqueeze(1)
                    if ref_img.shape[-2:] != image_size:
                        canvas_height, canvas_width = image_size
                        ref_height, ref_width = ref_img.shape[-2:]
                        white_canvas = torch.ones(
                            (3, 1, canvas_height, canvas_width),
                            device='cpu')  # [-1, 1]
                        scale = min(canvas_height / ref_height,
                                    canvas_width / ref_width)
                        new_height = int(ref_height * scale)
                        new_width = int(ref_width * scale)
                        resized_image = F.interpolate(
                            ref_img.squeeze(1).unsqueeze(0),
                            size=(new_height, new_width),
                            mode='bilinear',
                            align_corners=False).squeeze(0).unsqueeze(1)
                        top = (canvas_height - new_height) // 2
                        left = (canvas_width - new_width) // 2
                        white_canvas[:, :, top:top + new_height,
                                        left:left + new_width] = resized_image
                        ref_img = white_canvas
                    ref_tensors.append(ref_img)
                
            except:
                import traceback
                print(os.path.join(date_base, subitem['output_image']))
                print(index, self.items_data[index])
                print(traceback.format_exc())
            
         
            ############################################################################################################
            if index%10000==0:
                # ref_img.save('/GPFS/xy/code/_train/diffusion-pipe/outputs/tmp/%d_ref.png'%index)
                instance_image.save('/GPFS/xy/code/_train/diffusion-pipe/outputs/tmp3/%d_image.png'%index)
                t=transforms.ToPILImage()(ref_tensors[0].squeeze(1)/2+0.5)
                t.save('/GPFS/xy/code/_train/diffusion-pipe/outputs/tmp3/%d_ref0.png'%index)
                t=transforms.ToPILImage()(ref_tensors[1].squeeze(1)/2+0.5)
                t.save('/GPFS/xy/code/_train/diffusion-pipe/outputs/tmp3/%d_ref1.png'%index)
            img = self.image_transforms(instance_image)
            # ref_img = self.image_transforms(ref_img)
            ref_tensors = torch.stack(ref_tensors)
            ############################################################################################################
            # if invert:
            #     mask = 1-mask
            ############################################################################################################
            return {'image':img, 
                    'ref_image':ref_tensors, 
                    'ids':ids,
                    'mask':mask
            }
        except:
            import traceback
            print(index, self.items_data[index])
            print(f"########################################### {traceback.format_exc()} {index}#########################################")

        
    def __getitem__(self, index):
        batch = self.batches[index]
        img_list,ref_img_list,ids_list,mask_list,latent_mask_list = [],[],[],[],[]
        for i in range(len(batch)):
            # idx = random.randint(0,len(self.items_data)-10)
            idx = batch[i]
            x = self.getitem(idx)
            img_list.append(x['image'])
            ref_img_list.append(x['ref_image'])
            ids_list.append(x['ids'])
            mask_list.append(x['mask'])
            # latent_mask_list.append(x['latent_mask'])
            
        return {'image': torch.stack(img_list), 
                'ref_image':torch.stack(ref_img_list), 
                # 'latent_mask':torch.stack(latent_mask_list),
                'ids':torch.stack(ids_list),
                'mask':torch.stack(mask_list)
            }




def split_batch(batch, pieces):
    # Each of features, label is a tuple of tensors.
    features, label = batch
    split_size = features[0].size(0) // pieces
    # The tuples passed to Deepspeed need to only contain tensors. For None (e.g. mask, or optional conditioning), convert to empty tensor.
    split_features = zip(*(torch.split(tensor, split_size) if tensor is not None else [torch.tensor([])]*pieces for tensor in features))
    # split_features = zip(*(torch.split(tensor, split_size) if tensor is not None and not isinstance(tensor, list) else tuple(tensor) if isinstance(tensor, list) else [torch.tensor([])]*pieces for tensor in features))
    split_label = zip(*(torch.split(tensor, split_size) if tensor is not None else [torch.tensor([])]*pieces for tensor in label))
    # Deepspeed works with a tuple of (features, labels).
    return list(zip(split_features, split_label))

# zip(*(torch.split(tensor, split_size) if tensor is not None and not isinstance(tensor, list) else tuple(tensor) if isinstance(tensor, list) else [torch.tensor([])]*pieces for tensor in features))

# for tensor in features:
#     if tensor is not None:
#         if tyep(tensor)==list:
#             tensor
#         else:
#             torch.split(tensor, split_size)
#     else:
#         [torch.tensor([])]*pieces
    
# Splits an example (feature dict) along the batch dimension into a list of examples.
# Keeping this code because we might want to switch to this way of doing things eventually.
# def split_batch(example, pieces):
#     key, value = example.popitem()
#     input_batch_size = len(value)
#     example[key] = value
#     split_size = input_batch_size // pieces
#     examples = [{} for _ in range(pieces)]
#     for key, value in example.items():
#         assert len(value) == input_batch_size
#         for i, j in enumerate(range(0, input_batch_size, split_size)):
#             examples[i][key] = value[j:j+split_size]
#     return examples


# DataLoader that divides batches into microbatches for gradient accumulation steps when doing
# pipeline parallel training. Iterates indefinitely (deepspeed requirement). Keeps track of epoch.
# Updates epoch as soon as the final batch is returned (notably different from qlora-pipe).
class PipelineDataLoader:
    def __init__(self, dataset, model_engine, gradient_accumulation_steps, model, num_dataloader_workers=2):
        if len(dataset) == 0:
            raise RuntimeError(
                'Processed dataset was empty. Probably caused by rounding down for each size bucket.\n'
                'Try decreasing the global batch size, or increasing num_repeats.\n'
                # f'The dataset config that triggered this error was:\n{dataset.dataset_config}'
            )
        self.model = model
        self.dataset = dataset
        self.model_engine = model_engine
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.num_dataloader_workers = num_dataloader_workers
        self.iter_called = False
        self.eval_quantile = None
        self.epoch = 1
        self.num_batches_pulled = 0
        self.next_micro_batch = None
        self.recreate_dataloader = False
        # Be careful to only create the DataLoader some bounded number of times: https://github.com/pytorch/pytorch/issues/91252
        self._create_dataloader()
        self.data = self._pull_batches_from_dataloader()

    def reset(self):
        self.epoch = 1
        self.num_batches_pulled = 0
        self.next_micro_batch = None
        self.data = self._pull_batches_from_dataloader()

    def set_eval_quantile(self, quantile):
        self.eval_quantile = quantile

    def __iter__(self):
        self.iter_called = True
        return self

    def __len__(self):
        return len(self.dataset) * self.gradient_accumulation_steps

    def __next__(self):
        if self.next_micro_batch == None:
            self.next_micro_batch = next(self.data)
        ret = self.next_micro_batch
        try:
            self.next_micro_batch = next(self.data)
        except StopIteration:
            if self.recreate_dataloader:
                self._create_dataloader()
                self.recreate_dataloader = False
            self.data = self._pull_batches_from_dataloader()
            self.num_batches_pulled = 0
            self.next_micro_batch = None
            self.epoch += 1
        return ret

    def _create_dataloader(self, skip_first_n_batches=None):
        if skip_first_n_batches is not None:
            sampler = SkipFirstNSampler(skip_first_n_batches, len(self.dataset))
        else:
            sampler = None
        self.dataloader = torch.utils.data.DataLoader(
            self.dataset,
            pin_memory=True,
            batch_size=None,
            sampler=sampler,
            num_workers=self.num_dataloader_workers,
            persistent_workers=(self.num_dataloader_workers > 0),
        )

    def _pull_batches_from_dataloader(self):
        for batch in self.dataloader:
            features, label = self.model.prepare_inputs(batch, timestep_quantile=self.eval_quantile)
            target, mask = label
            # The target depends on the noise, so we must broadcast it from the first stage to the last.
            # NOTE: I had to patch the pipeline parallel TrainSchedule so that the LoadMicroBatch commands
            # would line up on the first and last stage so that this doesn't deadlock.
            target = self._broadcast_target(target)
            label = (target, mask)
            self.num_batches_pulled += 1
            for micro_batch in split_batch((features, label), self.gradient_accumulation_steps):
                yield micro_batch

    def _broadcast_target(self, target):
        model_engine = self.model_engine
        if not model_engine.is_pipe_parallel:
            return target

        assert model_engine.is_first_stage() or model_engine.is_last_stage()
        grid = model_engine.grid

        src_rank = grid.stage_to_global(0)
        dest_rank = grid.stage_to_global(model_engine.num_stages - 1)
        assert src_rank in grid.pp_group
        assert dest_rank in grid.pp_group
        target = target.to('cuda')  # must be on GPU to broadcast

        if model_engine.is_first_stage():
            dist.send(target, dest_rank)
        else:
            dist.recv(target, src_rank)
        return target

    # Only the first and last stages in the pipeline pull from the dataloader. Parts of the code need
    # to know the epoch, so we synchronize the epoch so the processes that don't use the dataloader
    # know the current epoch.
    def sync_epoch(self):
        process_group = dist.get_world_group()
        result = [None] * dist.get_world_size(process_group)
        torch.distributed.all_gather_object(result, self.epoch, group=process_group)
        max_epoch = -1
        for epoch in result:
            max_epoch = max(epoch, max_epoch)
        self.epoch = max_epoch

    def state_dict(self):
        return {
            'epoch': self.epoch,
            'num_batches_pulled': self.num_batches_pulled,
        }

    def load_state_dict(self, state_dict):
        assert not self.iter_called
        self.epoch = state_dict['epoch']
        # -1 because by preloading the next micro_batch, it's always going to have one more batch
        # pulled than the actual number of batches iterated by the caller.
        self.num_batches_pulled = state_dict['num_batches_pulled'] - 1
        self._create_dataloader(skip_first_n_batches=self.num_batches_pulled)
        self.data = self._pull_batches_from_dataloader()
        # Recreate the dataloader after the first pass so that it won't skip
        # batches again (we only want it to skip batches the first time).
        self.recreate_dataloader = True


class SkipFirstNSampler(torch.utils.data.Sampler):
    def __init__(self, n, dataset_length):
        super().__init__()
        self.n = n
        self.dataset_length = dataset_length

    def __len__(self):
        return self.dataset_length

    def __iter__(self):
        for i in range(self.n, self.dataset_length):
            yield i


if __name__ == '__main__':
    from utils import common
    common.is_main_process = lambda: True
    from contextlib import contextmanager
    @contextmanager
    def _zero_first():
        yield
    common.zero_first = _zero_first

    from utils import dataset as dataset_util
    dataset_util.DEBUG = True

    from models import flux
    model = flux.CustomFluxPipeline.from_pretrained('/data2/imagegen_models/FLUX.1-dev', torch_dtype=torch.bfloat16)
    model.model_config = {'guidance': 1.0, 'dtype': torch.bfloat16}

 
    items = json.load(open('/GPFS/xy/code/_train/FLUX_Kontext/MUSARGEN_1w_type.json','r'))
    
    bucket_size = {1:[1024,1024]}
    bucket_ratio = {k: v[1]/v[0] for k,v in bucket_size.items()}
    train_dataset = AspectRatioMyDataset(items_data=items, aspect_ratio=bucket_size, reslution=args.resolution)
    sampler = ImageSizeSampler(items, bucket_ratio, args.train_batch_size, seed= int(args.seed) if 'seed' in args else 0)

    # del text_encoders, tokenizers
    # gc.collect()
    # torch.cuda.empty_cache()
    
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=False,
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
        sampler = sampler
    )

    train_data.post_init(data_parallel_rank=0, data_parallel_world_size=1, per_device_batch_size=1, gradient_accumulation_steps=2)
    print(f'Dataset length: {len(train_data)}')

    for item in train_data:
        pass