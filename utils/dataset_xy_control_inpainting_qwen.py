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
import time

import transformers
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
        
        self.size_name = 'h_w'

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
                        'mj-general':'/GPFS/data/mj_zip_data',
                        'laion':'/GPFS/data/laion_aesthetics_6/image',
                        # 'playground_v2.5':'/mnt/nfs/file_server/public/xy/data/data/products/generated/playground_v2.5/images',
                        'ptx0_photo':'/GPFS/data/ptx0_photo_concept_bucket/image',
                        'dalle3':'/GPFS/data/dalle3',
                        'ideogram':'/GPFS/data/ideogram',
                        'SA1b':'/GPFS/data/sa1b',
                        'subject200k':'/GPFS/data/subjects200k/data',
                        'MUSAR':'/GPFS/taoyunkang/DreamO/datasets',
                        'anyinsertion_text':'/GPFS/data/anyinsertion',
                        'anyinsertion_mask':'/GPFS/data/anyinsertion/mask_prompt',
                        }
        self.cond_img_path = {
                        'mj-general':'/GPFS/data/mj_zip_data/conditions/mj_seg_BiRef',
                        'laion':'/GPFS/data/laion_aesthetics_6/conditions/aesthetics_6_seg_BiRef',
                        # 'playground_v2.5':'/mnt/nfs/file_server/public/xy/data/data/products/generated/playground_v2.5/conditions/mat_mask',
                        'ptx0_photo':'/GPFS/data/ptx0_photo_concept_bucket/conditions/ptx0_photo_seg_BiRef',
                        'dalle3':'/GPFS/data/ideogram/conditions/birefnet',
                        'ideogram':'/GPFS/data/ideogram/conditions/birefnet',
                        'SA1b':'/GPFS/data/sa1b_mask',
                        'subject200k':'/GPFS/data/subjects200k/condition/sam_mask',
                        'MUSAR':'/GPFS/taoyunkang/DreamO/datasets',
                        'anyinsertion_text':'/GPFS/data/anyinsertion',
                        'anyinsertion_mask':'/GPFS/data/anyinsertion/mask_prompt',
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
        # self.t5_tokenizer = HuggingfaceTokenizer(
        #             name='/GPFS/huggingface/hub/models--MAGREF-Video--MAGREF/snapshots/5e519b1b43def948c14d329d39f6a8359c8063c6/google/umt5-xxl', seq_len=512, clean='whitespace')
        self.qwen_tokenizer =transformers.Qwen2VLProcessor.from_pretrained('/GPFS/xy/code/_train/diffusion-pipe/configs/qwen_image/processor', local_files_only=True)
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
        
        random.seed(torch.distributed.get_rank()*(int(time.time_ns())%999))
        self.tmp_buckets = {}
        for idx, values in enumerate(self.json_mapping):
            h,w = values['h_w']
            try:
                size_ratio = h/w
            except:
                continue
            target_size = self.iter_find_nearest_ratio(self.bucket_ratio, size_ratio)
            if target_size not in self.tmp_buckets:
                self.tmp_buckets[target_size] = []
            self.tmp_buckets[target_size].append(idx)
        
        for i in self.tmp_buckets:
            random.shuffle(self.tmp_buckets[i])
            self.buckets.append(self.tmp_buckets[i])
            
        self.batches = []
        for indices in self.tmp_buckets.values():
            drop_last = len(indices) // self.batch_size * self.batch_size # adding drop last to aviod the additional images of each type of size
            for i in range(0, drop_last, self.batch_size):
                if len(indices[i:i+self.batch_size]) == self.batch_size:
                    self.batches.append(indices[i:i+self.batch_size])
        print('len batch',len(self.batches))
        print('before shuffle', torch.distributed.get_rank(),self.data_parallel_rank,self.batches[:3])
        # random.seed(0)
        random.shuffle(self.batches)
        print('after shuffle', torch.distributed.get_rank(),self.data_parallel_rank,self.batches[:3])
            
    def __len__(self):
        return len(self.batches)
    
    def get_random(self ):
        idx = random.randint(0,len(self.items_data))
        return self.__getitem__(idx)
    
    def load_image_for_vlm(self, pil_img):
        height, width = pil_img.height, pil_img.width

        if pil_img.mode not in ['RGB', 'RGBA'] and 'transparency' in pil_img.info:
            pil_img = pil_img.convert('RGBA')

        # add white background for transparent images
        if pil_img.mode == 'RGBA':
            canvas = Image.new('RGBA', pil_img.size, (255, 255, 255))
            canvas.alpha_composite(pil_img)
            pil_img = canvas.convert('RGB')
        else:
            pil_img = pil_img.convert('RGB')

        scale_factor = 1024 / math.sqrt(height*width)
        return ImageOps.scale(pil_img, scale_factor)
    
    def getitem(self, index):
        try:
            
            subitem = self.items_data[index]
            _type = self.items_data[index]['type']
            

            cur_type_dict =   {
                        "laion": ["new_caption", "prompt"],
                        "mj-general":["new_caption", "prompt"],
                        "ptx0_photo": ["prompt"],
                        "dalle3": ["short_caption", "blip2_caption"],
                        "ideogram": ["new_caption"],
                    }

            try:
                if _type in ['laion','mj-general']:
                    # text = self.items_data[index]["instance_prompt"]
                    text = self.items_data[index]["prompt"]
                if _type in ['anyinsertion_mask']:
                    if random.random()<0.5:
                        text = self.items_data[index]["obj_prompt"]
                    else:
                        text = self.items_data[index]["prompt"]
                elif _type in ['dalle3']:
                    if 'blip2_caption' in self.items_data[index]:
                        text = self.items_data[index]["blip2_caption"]
                    else:
                        text = self.items_data[index]["short_caption"]
                elif _type in ['ideogram']:
                        text = self.items_data[index]["new_caption"]
                elif _type in ['SA1b']:
                        text = self.items_data[index]["ori_caption"]
                        text = self.items_data[index]["phrases"][0]
                elif _type in ['subject200k']:
                        text = self.items_data[index]["description.item"]
                else:
                    # text = self.items_data[index]["instance_prompt"]
                    text = self.items_data[index]["prompt"]
            except:
                import traceback
                print(traceback.format_exc())

            if random.random()> 0.9:
                text = ''


            try:
                if _type=='ptx0_photo' and subitem['h_w'][0] + subitem['h_w'][1] > 5000:
                    instance_image = Image.fromarray(cv2.imread(os.path.join(self.img_dir[subitem['type']], subitem['source']))[:,:,::-1]).convert("RGB")
                else:
                    instance_image = Image.open(os.path.join(self.img_dir[subitem['type']], subitem['source'])).convert("RGB")
            except:
                try:
                    instance_image = Image.fromarray(cv2.imread(os.path.join(self.img_dir[subitem['type']], subitem['source']))[:,:,::-1]).convert("RGB")
                except:
                    t_h,t_w = subitem['h_w']
                    instance_image = Image.fromarray(np.zeros([t_h,t_w,3],np.uint8)).convert("RGB") 
                    text = 'a solid black image'
                    import traceback
                    print(os.path.join(self.img_dir[subitem['type']], subitem['source']))
                    print(index, self.items_data[index])
                    print(traceback.format_exc())

            mask_flag = 0
            try:
                if random.random()<2:
                    mask_flag = 1
                    if _type in ['anyinsertion_mask']:
                        cond_img = Image.open(os.path.join(self.cond_img_path[_type],self.items_data[index]['tar_mask'])).convert("RGB") 
                    elif _type in ['anyinsertion_text']:
                        tmp = np.zeros_like(np.array(instance_image))
                        tmp += 255
                        cond_img = Image.fromarray(tmp).convert("RGB") 
                    elif _type in ['MUSAR']:
                        cond_img = Image.open(os.path.join(self.cond_img_path[_type],self.items_data[index]['control_seg'])).convert("RGB") 
                        tmp = np.array(cond_img)
                        tmp[tmp>50] =255 
                        cond_img = Image.fromarray(tmp).convert("RGB") 
                    elif _type in ['subject200k']:
                        cond_img = Image.open(os.path.join(self.cond_img_path[_type],self.items_data[index]['control_seg'])).convert("RGB") 
                        tmp = np.array(cond_img)
                        tmp[tmp>0] =255 
                        cond_img = Image.fromarray(tmp).convert("RGB")
                        
                    else:
                        cond_img = Image.open(os.path.join(self.cond_img_path[_type],self.items_data[index]['control_seg'])).convert("RGB") 
                else:
                    mask_flag = 0
                    tmp = np.zeros_like(np.array(instance_image))
                    h,w,_ = tmp.shape
                    size = (random.randint(int(w / 16), w), random.randint( int(h / 16), h))
                    w_s = random.randint(0,w-size[0])
                    w_e = w_s+size[0]
                    h_s = random.randint(0,h-size[1])
                    h_e = h_s+size[1]
                    tmp[h_s:h_e,w_s:w_e,:] = 255
                    cond_img = Image.fromarray(tmp).convert("RGB") 
            except:
                mask_flag = 0
                tmp = np.zeros_like(np.array(instance_image))
                h,w,_ = tmp.shape
                size = (random.randint(int(w / 16), w), random.randint( int(h / 16), h))
                w_s = random.randint(0,w-size[0])
                w_e = w_s+size[0]
                h_s = random.randint(0,h-size[1])
                h_e = h_s+size[1]
                tmp[h_s:h_e,w_s:w_e,:] = 255
                cond_img = Image.fromarray(tmp).convert("RGB") 
                import traceback
                print(os.path.join(self.img_dir[subitem['type']], subitem['source']))
                print(index, self.items_data[index])
                print(traceback.format_exc())

            # text = self.get_prompt(subitem)#subitem["prompt"]
           
            size_ratio = subitem['h_w'][0] / subitem['h_w'][1]
            target_size_type = self.find_nearest_ratio(self.size_bucket, size_ratio)
            W, H = self.size_bucket[target_size_type]
            
            if not instance_image.mode == "RGB":
                instance_image = instance_image.convert("RGB")

            if H/W > subitem['h_w'][0] /subitem['h_w'][1]:
                instance_image = instance_image.resize((int(H/(subitem['h_w'][0] /subitem['h_w'][1]*W)*W) + 1,   H))
                cond_img = cond_img.resize((int(H/(subitem['h_w'][0] /subitem['h_w'][1]*W)*W) + 1,   H))
            else:
                instance_image = instance_image.resize((W,  int(W/(subitem['h_w'][1] /subitem['h_w'][0]*H)*H) + 1))
                cond_img = cond_img.resize((W,  int(W/(subitem['h_w'][1] /subitem['h_w'][0]*H)*H) + 1))

            # if random.random() < 0.2:
            #     cond_img = cond_img.filter(ImageFilter.MinFilter(random.choice(list(range(1,51,2)) ) ) )
            # center Crop
            y1 = np.max([(instance_image.size[0] -  W) //2 -1,0])
            x1 = np.max([(instance_image.size[1] -  H) //2 -1,0])
            instance_image = crop(instance_image, x1, y1, H,W)
            ori_cond_img = cond_img
            cond_img  = crop(cond_img,  x1, y1, H,W)

            cond_img_np = np.asarray(cond_img)
            if cond_img_np.max()==0:
                tmp = np.zeros_like(np.array(instance_image))
                h,w,_ = tmp.shape
                size = (random.randint(int(w / 16), w), random.randint( int(h / 16), h))
                w_s = random.randint(0,w-size[0])
                w_e = w_s+size[0]
                h_s = random.randint(0,h-size[1])
                h_e = h_s+size[1]
                tmp[h_s:h_e,w_s:w_e,:] = 255
                cond_img=Image.fromarray(tmp).convert("RGB") 
                cond_img_np = tmp

            ##########################################################################################
            # get single objext
            tmp_cond_img_np = cond_img_np
            signle_obj_cond_img = Image.fromarray(cond_img_np).convert("RGB")
            # 使用凸包mask
            ret, thresh = cv2.threshold(tmp_cond_img_np, 128, 255, cv2.THRESH_BINARY)
            contours, hierarchy = cv2.findContours(thresh[:,:,0], 2, 1)
            if len(contours)>0:
                max_contour = contours[0]
                for i in contours:
                    if max_contour.shape[0]<i.shape[0]:
                        max_contour = i
                hull = cv2.convexHull(max_contour)
                chull = np.zeros_like( cond_img_np )
                if random.random()<0.4:
                    chull = cv2.fillPoly(chull, pts =[hull], color=(255,255,255))
                else:
                    chull = cv2.fillPoly(chull, pts =[max_contour], color=(255,255,255))
                signle_obj_cond_img = Image.fromarray(chull)
            ##########################################################################################
    
            TMP = random.random()
            if TMP<0.3:
                #将mask膨胀
                _r = random.choice(list(range(21,91,2)) )
                kernel = np.ones((_r, _r), np.uint8)
                cond_img_np = cv2.dilate(cond_img_np, kernel, iterations = 1)
                cond_img = Image.fromarray(cond_img_np).convert("RGB")
                # 使用凸包mask
                ret, thresh = cv2.threshold(cond_img_np, 128, 255, cv2.THRESH_BINARY)
                contours, hierarchy = cv2.findContours(thresh[:,:,0], 2, 1)
                if len(contours)>0:
                    max_contour = contours[0]
                    for i in contours:
                        if max_contour.shape[0]<i.shape[0]:
                            max_contour = i
                    hull = cv2.convexHull(max_contour)
                    chull = np.zeros_like( cond_img_np )
                    chull = cv2.fillPoly(chull, pts =[hull], color=(255,255,255))
                    cond_img = Image.fromarray(chull)
            elif TMP>=0.3 and TMP<0.6:
                #将mask膨胀
                _r = random.choice(list(range(11,51,2)) )
                kernel = np.ones((_r, _r), np.uint8)
                cond_img_np = cv2.dilate(cond_img_np, kernel, iterations = 1)
                cond_img = Image.fromarray(cond_img_np).convert("RGB")
                # 使用凸包mask
                ret, thresh = cv2.threshold(cond_img_np, 128, 255, cv2.THRESH_BINARY)
                contours, hierarchy = cv2.findContours(thresh[:,:,0], 2, 1)
                if len(contours)>0:
                    max_contour = contours[0]
                    for i in contours:
                        if max_contour.shape[0]<i.shape[0]:
                            max_contour = i
                    chull = np.zeros_like( cond_img_np[:,:,0] )
                    chull = cv2.fillPoly(chull, pts =[max_contour], color=(255))
                    
                    mask = np.array(chull)
                    min_width = 4
                    max_width = np.random.uniform(min_width, 168)
                    width = int(np.random.uniform(min_width, max_width))
                    
                    idx=0
                    while idx<max_contour.shape[0]:
                    # for idx in range(max_contour.shape[0]):
                        if np.random.uniform(0, 1)<0.2:
                            width2 = max(5,int(np.random.normal(10, 100)))
                            width1 = max(5,int(np.random.normal(10, 100)))
                        else:
                            width2 = max(5,int(np.random.normal(100, 50)))
                            width1 = max(5,int(np.random.normal(100, 50)))
                        angle = int(np.random.uniform(0, 360))
                        cv2.ellipse(mask, (int(max_contour[idx][0][0]), int(max_contour[idx][0][1]) ),(width1, width2),angle,0,360, 255, -1)
                        _width = (width2+width1)/2
                        idx+=int(_width//3)
                    
                    mask = np.array(mask, np.uint8)
                    mask[chull>0] = 255
                    cond_img = Image.fromarray(np.array(mask).astype(np.uint8)).convert('RGB')
            
            elif TMP>=0.6 and TMP<0.9:
                #将mask膨胀
                _r = random.choice(list(range(11,41,2)) )
                kernel = np.ones((_r, _r), np.uint8)
                cond_img_np = cv2.dilate(cond_img_np, kernel, iterations = 1)
                cond_img = Image.fromarray(cond_img_np).convert("RGB")
                # 使用凸包mask
                ret, thresh = cv2.threshold(cond_img_np, 128, 255, cv2.THRESH_BINARY)
                contours, hierarchy = cv2.findContours(thresh[:,:,0], 2, 1)
                if len(contours)>0:
                    max_contour = contours[0]
                    for i in contours:
                        if max_contour.shape[0]<i.shape[0]:
                            max_contour = i
                    hull = cv2.convexHull(max_contour)
                    chull = np.zeros_like( cond_img_np[:,:,0] )
                    chull = cv2.fillPoly(chull, pts =[hull], color=(255))
                    
                    mask = np.array(chull)
                    min_width = 20
                    max_width = np.random.uniform(min_width, 168)
                    
                    w_min, w_max = np.min(max_contour[:,0,0]), np.max(max_contour[:,0,0])
                    h_min, h_max = np.min(max_contour[:,0,1]), np.max(max_contour[:,0,1])
                    _w = w_max-w_min
                    _h = h_max-h_min
                    min_width = 20
                    max_width = min(168,max(_w,_h)*0.5)
                    
                    width = int(np.random.uniform(min_width, max_width))
                    
                    #将轮廓线上的找到
                    final_vecs = []
                    for idx in range(hull.shape[0]-1):
                        vx = hull[idx+1][0][0] - hull[idx][0][0]
                        vy = hull[idx+1][0][1] - hull[idx][0][1]
                        length = math.sqrt( vx**2 + vy**2 )
                        vec_nums = int(length//50+2)
                        vxs = np.linspace(hull[idx][0][0], hull[idx+1][0][0], vec_nums)
                        vys = np.linspace(hull[idx][0][1], hull[idx+1][0][1], vec_nums)
                        for j in range(vec_nums-1):
                            final_vecs.append([vxs[j], vys[j]])
    
                    idx=0
                    # for idx in range(hull.shape[0]):
                    while idx<len(final_vecs):
                        # width2 = int(np.random.uniform(min_width, max_width))
                        # width1 = int(np.random.uniform(min_width, max_width))
                        if np.random.uniform(0, 1)<0.2:
                            width2 = max(5,int(np.random.normal(10, 100)))
                            width1 = max(5,int(np.random.normal(10, 100)))
                        else:
                            width2 = max(5,int(np.random.normal(100, 50)))
                            width1 = max(5,int(np.random.normal(100, 50)))
                        angle = int(np.random.uniform(0, 360))
                        # width=1
                        cv2.ellipse(mask,(int(final_vecs[idx][0]), int(final_vecs[idx][1]) ),(width1, width2),angle,0,360,255,-1)
                        _width = (width2+width1)
                        tmp = idx+1
                        while tmp<len(final_vecs):
                            l = math.sqrt( (final_vecs[tmp][0]-final_vecs[idx][0])**2+(final_vecs[tmp][1]-final_vecs[idx][1])**2 )
                            if l<_width//3:
                                tmp+=1
                            else:
                                break
                        idx = tmp
                    mask = np.array(mask, np.uint8)
                    mask[chull>0] = 255
                    cond_img = Image.fromarray(np.array(mask).astype(np.uint8)).convert('RGB')
            else:
                ones = np.ones_like(cond_img_np)
                ones = ones*255
                cond_img = Image.fromarray(ones).convert("RGB")
                    
                            
            ############################################################################################################
            
            _w,_h = instance_image.size
            subject_imgs = []
            if _type in ['MUSAR']:
                ref_image = Image.open(os.path.join(self.img_dir[subitem['type']], subitem['ref_img'])).convert("RGB")
                subject_imgs.append(ref_image)
            elif _type in ['anyinsertion_mask','anyinsertion_text']:
                ref_mask = Image.open(os.path.join(self.cond_img_path[_type],self.items_data[index]['ref_mask'])).convert("RGB") 
                ref_img = Image.open(os.path.join(self.cond_img_path[_type],self.items_data[index]['ref_image'])).convert("RGB") 
                obj_mask = np.array(ref_mask)
                np_ref_image = np.array(ref_img)
                np_ref_image[obj_mask==0] = 255
                crop_x,crop_y = np.where(obj_mask[:,:,0]>0)
                if len(crop_x)>10 and len(crop_y)>10:
                    min_h,min_w,max_h,max_w = np.min(crop_x),np.min(crop_y),np.max(crop_x),np.max(crop_y)
                    len_h = np.random.uniform(1.01,1.2)*(max_h-min_h)
                    len_w = np.random.uniform(1.01,1.2)*(max_w-min_w)
                    center_h,center_w = (max_h+min_h)/2, (max_w+min_w)/2
                    start_h = max(0, int(center_h-len_h/2))
                    end_h =  min(_h, int(center_h+len_h/2))
                    start_w = max(0, int(center_w-len_w/2))
                    end_w =  min(_w, int(center_w+len_w/2))
                    if end_h-start_h<10 or end_w-start_w<10:
                        crop_np_ref_image = np_ref_image
                    else:
                        crop_np_ref_image = np_ref_image[start_h:end_h+1,start_w:end_w+1,:]
                    subject_imgs.append(Image.fromarray(crop_np_ref_image))
                else:
                    print('!!!!!!!!!!!!!!!!!!!!error object is too small')
                    subject_imgs.append(Image.fromarray(np_ref_image))
            elif _type in ['subject200k']:
                ref_mask = Image.open(os.path.join(self.cond_img_path[_type],self.items_data[index]['pair_control_seg'])).convert("RGB") 
                ref_img = Image.open(os.path.join(self.img_dir[_type],self.items_data[index]['pair_source'])).convert("RGB") 
                obj_mask = np.array(ref_mask)
                np_ref_image = np.array(ref_img)
                np_ref_image[obj_mask==0] = 255
                crop_x,crop_y = np.where(obj_mask[:,:,0]>0)
                if len(crop_x)>10 and len(crop_y)>10:
                    min_h,min_w,max_h,max_w = np.min(crop_x),np.min(crop_y),np.max(crop_x),np.max(crop_y)
                    len_h = np.random.uniform(1.01,1.2)*(max_h-min_h)
                    len_w = np.random.uniform(1.01,1.2)*(max_w-min_w)
                    center_h,center_w = (max_h+min_h)/2, (max_w+min_w)/2
                    start_h = max(0, int(center_h-len_h/2))
                    end_h =  min(_h, int(center_h+len_h/2))
                    start_w = max(0, int(center_w-len_w/2))
                    end_w =  min(_w, int(center_w+len_w/2))
                    if end_h-start_h<10 or end_w-start_w<10:
                        crop_np_ref_image = np_ref_image
                    else:
                        crop_np_ref_image = np_ref_image[start_h:end_h+1,start_w:end_w+1,:]
                    subject_imgs.append(Image.fromarray(crop_np_ref_image))
                else:
                    print('!!!!!!!!!!!!!!!!!!!!error object is too small')
                    subject_imgs.append(Image.fromarray(np_ref_image))
            else:
                obj_mask = np.array(signle_obj_cond_img)
                np_instance_image = np.array(instance_image)
                np_instance_image[obj_mask==0] = 255
                crop_x,crop_y = np.where(obj_mask[:,:,0]>0)
                if len(crop_x)>10 and len(crop_y)>10:
                    min_h,min_w,max_h,max_w = np.min(crop_x),np.min(crop_y),np.max(crop_x),np.max(crop_y)
                    len_h = np.random.uniform(1.01,1.2)*(max_h-min_h)
                    len_w = np.random.uniform(1.01,1.2)*(max_w-min_w)
                    center_h,center_w = (max_h+min_h)/2, (max_w+min_w)/2
                    start_h = max(0, int(center_h-len_h/2))
                    end_h =  min(_h, int(center_h+len_h/2))
                    start_w = max(0, int(center_w-len_w/2))
                    end_w =  min(_w, int(center_w+len_w/2))
                    if end_h-start_h<10 or end_w-start_w<10:
                        crop_np_instance_image = np_instance_image
                    else:
                        crop_np_instance_image = np_instance_image[start_h:end_h+1,start_w:end_w+1,:]
                    subject_imgs.append(Image.fromarray(crop_np_instance_image))
                else:
                    print('!!!!!!!!!!!!!!!!!!!!error object is too small')
                    subject_imgs.append(Image.fromarray(np_instance_image))
                
            image_size = [_h, _w]
            ref_tensors = []
            ref_pil = []
            for subject_img in subject_imgs:
                ref_img = subject_img
                canvas_height, canvas_width = image_size
                ref_width, ref_height  = ref_img.size
                scale = min(canvas_height / ref_height,
                                canvas_width / ref_width)
                new_size = (int(ref_img.width * scale + 0.5), int(ref_img.height * scale + 0.5))
                ref_img = ref_img.resize(new_size, Image.LANCZOS)
                # if np.random.uniform(0,1)<0.5:
                bg = Image.new('RGB', (canvas_width, canvas_height), (255, 255, 255))
                x = (canvas_width - ref_img.width) // 2
                y = (canvas_height - ref_img.height) // 2
                bg.paste(ref_img, (x, y))
                ref_pil.append(bg)
                ref_img = TF.to_tensor(bg).sub_(0.5).div_(
                    0.5)
                # else:
                #     ref_pil.append(ref_img)
                #     ref_img = TF.to_tensor(ref_img).sub_(0.5).div_(
                #         0.5).unsqueeze(1)

                # ref_img = TF.to_tensor(ref_img).sub_(0.5).div_(
                #     0.5).unsqueeze(1)
                # if ref_img.shape[-2:] != image_size:
                #     canvas_height, canvas_width = image_size
                #     ref_height, ref_width = ref_img.shape[-2:]
                #     white_canvas = torch.ones(
                #         (3, 1, canvas_height, canvas_width),
                #         device='cpu')  # [-1, 1]
                #     scale = min(canvas_height / ref_height,
                #                 canvas_width / ref_width)
                #     new_height = int(ref_height * scale)
                #     new_width = int(ref_width * scale)
                #     resized_image = F.interpolate(
                #         ref_img.squeeze(1).unsqueeze(0),
                #         size=(new_height, new_width),
                #         mode='bilinear',
                #         align_corners=False).squeeze(0).unsqueeze(1)
                #     top = (canvas_height - new_height) // 2
                #     left = (canvas_width - new_width) // 2
                #     white_canvas[:, :, top:top + new_height,
                #                     left:left + new_width] = resized_image
                #     ref_img = white_canvas
                ref_tensors.append(ref_img)
                    
            
            ############################################################################################################
            
            template = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n<|im_start|>assistant\n"
            drop_idx = 64
            # print(text)
            text =  [template.format(text)]  
            images = [
                self.load_image_for_vlm(file)
                for file in ref_pil
            ]
            qwen_outputs = self.qwen_tokenizer(
                text=text,
                images=images,
                padding=True,
                return_tensors="pt",
            )
            qwen_input_ids = qwen_outputs['input_ids']
            qwen_attention_mask = qwen_outputs['attention_mask']
            if 'pixel_values' in qwen_outputs:
                qwen_pixel_values = qwen_outputs['pixel_values']
                qwen_image_grid_thw = qwen_outputs['image_grid_thw']
            ############################################################################################################
            img = self.image_transforms(instance_image)
            # mask_obj = self.conditioning_image_transforms(signle_obj_cond_img)
            mask_image = self.image_transforms(cond_img)
            # ref_img = self.image_transforms(ref_img)
            ref_tensors = ref_tensors[0]
            ############################################################################################################
            if index%100000==0:
                # ref_img.save('/GPFS/xy/code/_train/diffusion-pipe/outputs/tmp/%d_ref.png'%index)
                cond_img.save('/GPFS/xy/code/_train/diffusion-pipe/outputs/tmp_qwen_control_inpaint/%d_mask_%s.png'%(index,_type))
                instance_image.save('/GPFS/xy/code/_train/diffusion-pipe/outputs/tmp_qwen_control_inpaint/%d_image.png'%index)
                t=transforms.ToPILImage()(ref_tensors.squeeze(1)/2+0.5)
                t.save('/GPFS/xy/code/_train/diffusion-pipe/outputs/tmp_qwen_control_inpaint/%d_ref.png'%index)
            ############################################################################################################
            return {'image':img, 
                    'image_mask':mask_image,
                    'ref_image':ref_tensors, 
                    'text_ids':qwen_input_ids,
                    'text_mask':qwen_attention_mask,
                    'qwen_pixel_values':qwen_pixel_values,
                    'qwen_image_grid':qwen_image_grid_thw,
                    'is_success':True
            }
        except:
            import traceback
            print(index, self.items_data[index])
            print(f"########################################### {traceback.format_exc()} {index}#########################################")
            template = "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n<|im_start|>assistant\n"
            drop_idx = 64
            text = [template.format(text)]   
            qwen_outputs = self.qwen_tokenizer(
                text=["a black image"],
                images=[Image.new('RGB', (512, 512), (255, 255, 255))],
                padding=True,
                return_tensors="pt",
            )
            qwen_input_ids = qwen_outputs['input_ids']
            qwen_attention_mask = qwen_outputs['attention_mask']
            if 'pixel_values' in qwen_outputs:
                qwen_pixel_values = qwen_outputs['pixel_values']
                qwen_image_grid_thw = qwen_outputs['image_grid_thw']
            return {'image':torch.zeros([3, H, W]), 
                    'image_mask':torch.zeros([3, H, W]),
                    'ref_image':torch.zeros([1, 3, 1, H, W]), 
                    'text_ids':qwen_input_ids,
                    'text_mask':qwen_attention_mask,
                    'qwen_pixel_values':qwen_pixel_values,
                    'qwen_image_grid':qwen_image_grid_thw,
                    'is_success':False
            }

        
    def __getitem__(self, index):
        batch = self.batches[index]
        img_list,ref_img_list,text_ids_list,text_mask_list,qwen_pixel_values,qwen_image_grid,image_mask_list = [],[],[],[],[],[],[]
        for i in range(len(batch)):
            # idx = random.randint(0,len(self.items_data)-10)
            idx = batch[i]
            x = self.getitem(idx)
            if x['is_success']==False:
                if i==0:
                    x= self.getitem(batch[i+1])
                else:
                    x= self.getitem(batch[i-1])
            img_list.append(x['image'])
            ref_img_list.append(x['ref_image'])
            image_mask_list.append(x['image_mask'])
            text_ids_list.append(x['text_ids'])
            text_mask_list.append(x['text_mask'])
            qwen_pixel_values.append(x['qwen_pixel_values'])
            qwen_image_grid.append(x['qwen_image_grid'])
            # latent_mask_list.append(x['latent_mask'])
            
        max_seq_len = max([e.size(1) for e in text_ids_list])
        text_ids_list = [torch.cat([u, u.new_zeros(u.size(0),max_seq_len - u.size(1))+151643],dim=1) for u in text_ids_list]
        text_mask_list = [torch.cat([u, u.new_zeros(u.size(0),max_seq_len - u.size(1))],dim=1)  for u in text_mask_list]
            
        return {'image': torch.stack(img_list), 
                'ref_image':torch.stack(ref_img_list), 
                'image_mask':torch.stack(image_mask_list),
                'text_ids':torch.stack(text_ids_list),
                'text_mask':torch.stack(text_mask_list),
                'qwen_pixel_values':torch.stack(qwen_pixel_values),
                'qwen_image_grid':torch.stack(qwen_image_grid),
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