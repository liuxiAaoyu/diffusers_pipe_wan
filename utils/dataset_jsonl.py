from pathlib import Path
import os.path
import random
from collections import defaultdict
import math
import os
import hashlib
import json

import numpy as np
import torch
from deepspeed.utils.logging import logger
from deepspeed import comm as dist
import datasets
from datasets.fingerprint import Hasher
from PIL import Image
import imageio
import torchvision.transforms.functional as TF
import multiprocess as mp

from utils.common import is_main_process, VIDEO_EXTENSIONS, round_to_nearest_multiple
from utils.image_processing import process_refimg


DEBUG = False
IMAGE_SIZE_ROUND_TO_MULTIPLE = 32
NUM_PROC = min(8, os.cpu_count())


def shuffle_with_seed(l, seed=None):
    rng_state = random.getstate()
    random.seed(seed)
    random.shuffle(l)
    random.setstate(rng_state)


def _map_and_cache(dataset, map_fn, cache_dir, cache_file_prefix='', new_fingerprint_args=None, regenerate_cache=False, caching_batch_size=1):
    new_fingerprint_args = [] if new_fingerprint_args is None else new_fingerprint_args
    new_fingerprint_args.append(dataset._fingerprint)
    new_fingerprint = Hasher.hash(new_fingerprint_args)
    # The cache file name should include .arrow extension for datasets.map
    # datasets.map will create a directory with this name (without .arrow)
    # and put the actual arrow files inside.
    cache_file_name_with_ext = cache_dir / f'{cache_file_prefix}{new_fingerprint}.arrow'
    cache_dir_name = str(Path(cache_file_name_with_ext).with_suffix('')) # This is the directory datasets.map creates

    if map_fn is None:
        # When map_fn is None, we are just loading from cache
        # datasets.load_from_disk expects a directory, which datasets.map creates
        # So, we need to remove the .arrow extension to get the directory path
        cache_dir_name = str(Path(cache_file_name_with_ext).with_suffix('')) # Remove .arrow extension
        print(f"Attempting to load from cache directory: {cache_dir_name}") # DEBUG PRINT
        if os.path.exists(cache_dir_name):
            print(f"Cache directory exists: {cache_dir_name}") # DEBUG PRINT
            return datasets.load_from_disk(cache_dir_name)
        else:
            print(f"Cache directory DOES NOT exist: {cache_dir_name}") # DEBUG PRINT
            raise FileNotFoundError(f"Cache directory not found: {cache_dir_name}")

    dataset = dataset.map(
        map_fn,
        cache_file_name=str(cache_file_name_with_ext), # Pass the name with .arrow extension
        load_from_cache_file=(not regenerate_cache),
        writer_batch_size=100, # Keep a reasonable batch size for writing
        new_fingerprint=new_fingerprint,
        remove_columns=dataset.column_names,
        batched=True,
        batch_size=caching_batch_size,
        num_proc=NUM_PROC,
    )
    dataset.set_format('torch')
    
    # Explicitly save to disk to ensure data is flushed and directory is created/synced
    # This is the most robust way to ensure the cache is available for load_from_disk
    if regenerate_cache or not os.path.exists(cache_dir_name): # Only save if regenerating or if dir doesn't exist
        dataset.save_to_disk(cache_dir_name) # <--- Add this line

    return dataset


class SizeBucketDataset:
    def __init__(self, metadata_dataset, directory_config, size_bucket, model_name):
        self.metadata_dataset = metadata_dataset
        self.directory_config = directory_config
        self.size_bucket = size_bucket
        self.model_name = model_name
        self.path = Path(self.directory_config['path'])
        self.cache_dir = self.path / 'cache' / self.model_name / f'cache_{size_bucket[0]}x{size_bucket[1]}x{size_bucket[2]}'
        os.makedirs(self.cache_dir, exist_ok=True)
        self.num_repeats = self.directory_config['num_repeats']
        if self.num_repeats <= 0:
            raise ValueError(f'num_repeats must be >0, was {self.num_repeats}')

        self.gt_latent_dataset = None
        self.text_embedding_dataset = None
        self.reference_features_dataset = None

    def _load_cache_file(self, map_fn, cache_file_prefix, regenerate_cache, caching_batch_size):
        return _map_and_cache(
            self.metadata_dataset,
            map_fn,
            self.cache_dir,
            cache_file_prefix=cache_file_prefix,
            regenerate_cache=regenerate_cache,
            caching_batch_size=caching_batch_size,
        )

    def cache_gt_latents(self, map_fn, regenerate_cache=False, caching_batch_size=1):
        print(f'caching GT latents: {self.size_bucket}')
        self.gt_latent_dataset = self._load_cache_file(map_fn, 'gt_latents_', regenerate_cache, caching_batch_size)

    def cache_text_embeddings(self, map_fn, i, regenerate_cache=False, caching_batch_size=1):
        print(f'caching text embeddings: {self.size_bucket}')
        self.text_embedding_dataset = self._load_cache_file(map_fn, f'text_embeddings_{i}_', regenerate_cache, caching_batch_size)

    def cache_reference_features(self, map_fn, regenerate_cache=False, caching_batch_size=1):
        print(f'caching reference features: {self.size_bucket}')
        self.reference_features_dataset = self._load_cache_file(map_fn, 'ref_features_', regenerate_cache, caching_batch_size)

    def __getitem__(self, idx):
        idx = idx % len(self.metadata_dataset)
        gt_data = self.gt_latent_dataset[idx]
        text_data = self.text_embedding_dataset[idx]
        ref_data = self.reference_features_dataset[idx]
        
        ret = {**gt_data, **text_data, **ref_data}
        ret['prompt'] = self.metadata_dataset[idx]['prompt'] # Ensure prompt is included
        ret['ground_truth_media'] = self.metadata_dataset[idx]['ground_truth_media'] # For debugging/logging
        return ret

    def __len__(self):
        return int(len(self.metadata_dataset) * self.num_repeats)


class ConcatenatedBatchedDataset:
    def __init__(self, datasets):
        self.datasets = datasets
        self.post_init_called = False

    def post_init(self, batch_size, batch_size_image):
        iteration_order = []
        size_bucket = self.datasets[0].size_bucket
        for i, ds in enumerate(self.datasets):
            assert ds.size_bucket == size_bucket
            iteration_order.extend([i]*len(ds))
        shuffle_with_seed(iteration_order, 0)
        cumulative_sums = [0] * len(self.datasets)
        for k, dataset_idx in enumerate(iteration_order):
            iteration_order[k] = (dataset_idx, cumulative_sums[dataset_idx])
            cumulative_sums[dataset_idx] += 1
        self.iteration_order = iteration_order
        self.batch_size = batch_size_image if size_bucket[-1] == 1 else batch_size
        self._make_divisible_by(self.batch_size)
        self.post_init_called = True

    def __len__(self):
        assert self.post_init_called
        return len(self.iteration_order) // self.batch_size

    def __getitem__(self, idx):
        assert self.post_init_called
        start = idx * self.batch_size
        end = start + self.batch_size
        return [self.datasets[i][j] for i, j in self.iteration_order[start:end]]

    def _make_divisible_by(self, n):
        new_length = (len(self.iteration_order) // n) * n
        self.iteration_order = self.iteration_order[:new_length]
        if new_length == 0 and is_main_process():
            logger.warning(f"size bucket {self.datasets[0].size_bucket} is being completely dropped because it doesn't have enough images")


class DirectoryDataset:
    def __init__(self, directory_config, dataset_config, model_name, framerate=None, skip_dataset_validation=False):
        self._set_defaults(directory_config, dataset_config)
        self.directory_config = directory_config
        self.dataset_config = dataset_config
        if not skip_dataset_validation:
            self.validate()
        self.model_name = model_name
        self.framerate = framerate
        self.enable_ar_bucket = directory_config.get('enable_ar_bucket', dataset_config.get('enable_ar_bucket', False))
        # Configure directly from user-specified size buckets.
        self.size_buckets_config = directory_config.get('size_buckets', dataset_config.get('size_buckets', None))
        self.use_size_buckets = (self.size_buckets_config is not None)
        if self.use_size_buckets:
            # sort size bucket from longest frame length to shortest
            self.size_buckets_config.sort(key=lambda t: t[-1], reverse=True)
            self.size_buckets_config = np.array(self.size_buckets_config)
        else:
            self.resolutions = self._process_user_provided_resolutions(
                directory_config.get('resolutions', dataset_config['resolutions'])
            )
        self.shuffle = directory_config.get('cache_shuffle_num', dataset_config.get('cache_shuffle_num', 0))
        self.directory_config['cache_shuffle_num'] = self.shuffle # Make accessible if it wasn't yet, for picking one out
        self.shuffle_delimiter = directory_config.get('cache_shuffle_delimiter', dataset_config.get('cache_shuffle_delimiter', ", "))
        self.path = Path(self.directory_config['path'])
        self.mask_path = Path(self.directory_config['mask_path']) if 'mask_path' in self.directory_config else None
        # For testing. Default if a mask is missing.
        self.default_mask_file = Path(self.directory_config['default_mask_file']) if 'default_mask_file' in self.directory_config else None
        self.cache_dir = self.path / 'cache' / self.model_name

        if not self.path.exists() or not self.path.is_dir():
            raise RuntimeError(f'Invalid path: {self.path}')
        if self.mask_path is not None and (not self.mask_path.exists() or not self.mask_path.is_dir()):
            raise RuntimeError(f'Invalid mask_path: {self.mask_path}')
        if self.default_mask_file is not None and (not self.default_mask_file.exists() or not self.default_mask_file.is_file()):
            raise RuntimeError(f'Invalid default_mask_file: {self.default_mask_file}')

        if self.use_size_buckets:
            self.ars = np.array([w / h for w, h, _ in self.size_buckets_config])
        elif not self.enable_ar_bucket:
            self.ars = np.array([1.0])
        elif ars := self.directory_config.get('ar_buckets', self.dataset_config.get('ar_buckets', None)):
            self.ars = self._process_user_provided_ars(ars)
        else:
            min_ar = self.directory_config.get('min_ar', self.dataset_config['min_ar'])
            max_ar = self.directory_config.get('max_ar', self.dataset_config['max_ar'])
            num_ar_buckets = self.directory_config.get('num_ar_buckets', self.dataset_config['num_ar_buckets'])
            self.ars = np.geomspace(min_ar, max_ar, num=num_ar_buckets)
        self.log_ars = np.log(self.ars)
        frame_buckets = self.directory_config.get('frame_buckets', self.dataset_config.get('frame_buckets', [1]))
        if 1 not in frame_buckets:
            # always have an image bucket for convenience
            frame_buckets.append(1)
        frame_buckets.sort()
        self.frame_buckets = np.array(frame_buckets)

    def validate(self):
        resolutions = self.directory_config.get('resolutions', self.dataset_config.get('resolutions', []))
        if len(resolutions) > 3:
            if is_main_process():
                print('WARNING: You have set a lot of resolutions in the dataset config. Please read the comments in the example dataset.toml file,'\
                      ' and make sure you understand what this setting does. If you still want to proceed with the current configuration,'\
                      ' run the script with the --i_know_what_i_am_doing flag.')
            quit()

    def cache_metadata(self, regenerate_cache=False):
        files = list(self.path.glob('*'))
        # deterministic order
        files.sort()

        # Mask can have any extension, it just needs to have the same stem as the image.
        mask_file_stems = {path.stem: path for path in self.mask_path.glob('*') if path.is_file()} if self.mask_path is not None else {}

        image_files = []
        caption_files = []
        mask_files = []
        for file in files:
            if not file.is_file() or file.suffix == '.txt' or file.suffix == '.npz' or file.suffix == '.json':
                continue
            image_file = file
            caption_file = image_file.with_suffix('.txt')
            if not os.path.exists(caption_file):
                caption_file = ''
            image_files.append(str(image_file))
            caption_files.append(str(caption_file))
            if image_file.stem in mask_file_stems:
                mask_files.append(str(mask_file_stems[image_file.stem]))
            elif self.default_mask_file is not None:
                mask_files.append(str(self.default_mask_file))
            else:
                if self.mask_path is not None:
                    logger.warning(f'No mask file was found for image {image_file}, not using mask.')
                mask_files.append(None)
        assert len(image_files) > 0, f'Directory {self.path} had no images/videos!'

        metadata_dataset = datasets.Dataset.from_dict({'image_file': image_files, 'caption_file': caption_files, 'mask_file': mask_files})
        # Shuffle the data. Use a deterministic seed, so the dataset is identical on all processes.
        # Seed is based on the hash of the directory path, so that if directories have the same set of images, they are shuffled differently.
        seed = int(hashlib.md5(str.encode(str(self.path))).hexdigest(), 16) % int(1e9)
        metadata_dataset = metadata_dataset.shuffle(seed=seed)
        metadata_map_fn = self._metadata_map_fn()
        fingerprint = Hasher.hash([metadata_dataset._fingerprint, metadata_map_fn])
        print('caching metadata')
        metadata_dataset = metadata_dataset.map(
            metadata_map_fn,
            cache_file_name=str(self.cache_dir / f'metadata/metadata_{fingerprint}.arrow'),
            load_from_cache_file=(not regenerate_cache),
            batched=True,
            batch_size=1,
            num_proc=NUM_PROC,
            remove_columns=metadata_dataset.column_names,
        )

        grouped_metadata = defaultdict(lambda: defaultdict(list))
        for example in metadata_dataset:
            if self.use_size_buckets:
                grouping_key = tuple(example['size_bucket'])
            else:
                grouping_key = example['ar_bucket']
                grouping_key = (grouping_key[0], int(grouping_key[1]))
            d = grouped_metadata[grouping_key]
            for k, v in example.items():
                d[k].append(v)

        if self.use_size_buckets:
            self.size_bucket_datasets = []
            for size_bucket, metadata in grouped_metadata.items():
                metadata = datasets.Dataset.from_dict(metadata)
                self.size_bucket_datasets.append(
                    SizeBucketDataset(
                        metadata,
                        self.directory_config,
                        size_bucket,
                        self.model_name,
                    )
                )
        else:
            self.ar_bucket_datasets = []
            for ar_bucket, metadata in grouped_metadata.items():
                metadata = datasets.Dataset.from_dict(metadata)
                self.ar_bucket_datasets.append(
                    ARBucketDataset(
                        ar_bucket,
                        self.resolutions,
                        metadata,
                        self.directory_config,
                        self.model_name,
                    )
                )

    def _set_defaults(self, directory_config, dataset_config):
        directory_config.setdefault('enable_ar_bucket', dataset_config.get('enable_ar_bucket', False))
        directory_config.setdefault('shuffle_tags', dataset_config.get('shuffle_tags', False))
        directory_config.setdefault('caption_prefix', dataset_config.get('caption_prefix', ''))
        directory_config.setdefault('num_repeats', dataset_config.get('num_repeats', 1))

    def _metadata_map_fn(self):
        captions_file = self.path / 'captions.json'
        if captions_file.exists():
            with open(captions_file) as f:
                caption_data = json.load(f)
        else:
            caption_data = None

        def fn(example):
            # batch size always 1
            caption_file = example['caption_file'][0]
            image_file = example['image_file'][0]
            captions = None
            if caption_data is not None:
                captions = caption_data.get(Path(image_file).name, None)
                if captions is None:
                    logger.warning(f'Image file {image_file} does not have an entry in captions.json')
                else:
                    assert isinstance(captions, list), 'captions.json must contain lists of captions'
            if captions is None and caption_file:
                with open(caption_file) as f:
                    captions = [f.read().strip()]
            if captions is None:
                captions = ['']
                logger.warning(f'Cound not find caption for {image_file}. Using empty caption.')
            # if self.directory_config['shuffle_tags'] and self.shuffle == 0: # backwards compatibility
            #     self.shuffle = 1
            # captions = shuffle_captions(captions, self.shuffle, self.shuffle_delimiter, self.directory_config['caption_prefix']) # Removed for now
            empty_return = {'image_file': [], 'mask_file': [], 'caption': [], 'ar_bucket': [], 'size_bucket': [], 'is_video': []}

            image_file = Path(image_file)
            if image_file.suffix == '.webp':
                frames = imageio.get_reader(image_file).get_length()
                if frames > 1:
                    raise NotImplementedError('WebP videos are not supported.')
            try:
                if image_file.suffix in VIDEO_EXTENSIONS:
                    meta = imageio.v3.immeta(image_file)
                    first_frame = next(imageio.v3.imiter(image_file))
                    height, width = first_frame.shape[:2]
                    assert self.framerate is not None, "Need model framerate but don't have it. This shouldn't happen. Is the framerate attribute on the model set?"
                    frames = int(self.framerate * meta['duration'])
                else:
                    pil_img = Image.open(image_file)
                    width, height = pil_img.size
                    frames = 1
            except Exception:
                logger.warning(f'Media file {image_file} could not be opened. Skipping.')
                return empty_return
            is_video = (frames > 1)
            log_ar = np.log(width / height)

            if self.use_size_buckets:
                size_bucket = self._find_closest_size_bucket(log_ar, frames, is_video)
                if size_bucket is None:
                    print(f'video with frames={frames} is being skipped because it is too short')
                    return empty_return
                ar_bucket = None
            else:
                ar_bucket = self._find_closest_ar_bucket(log_ar, frames, is_video)
                if ar_bucket is None:
                    print(f'video with frames={frames} is being skipped because it is too short')
                    return empty_return
                size_bucket = None

            return {
                'image_file': [str(image_file)],
                'mask_file': [example['mask_file'][0]],
                'caption': [captions],
                'ar_bucket': [ar_bucket],
                'size_bucket': [size_bucket],
                'is_video': [is_video]
            }

        return fn

    def _find_closest_ar_bucket(self, log_ar, frames, is_video):
        # Best AR bucket is the one with the smallest AR difference in log space.
        i = np.argmin(np.abs(log_ar - self.log_ars))
        # find closest frame bucket where the number of frames is greater than or equal to the bucket
        diffs = frames - self.frame_buckets
        positive_diffs = diffs[diffs >= 0]
        if len(positive_diffs) == 0:
            # video not long enough to find any valid frame bucket
            return None
        j = np.argmin(positive_diffs)
        if is_video and self.frame_buckets[j] == 1:
            # don't let video be mapped to the image frame bucket
            return None
        ar_bucket = (self.ars[i], self.frame_buckets[j])
        return ar_bucket

    def _find_closest_size_bucket(self, log_ar, frames, is_video):
        # Best AR bucket is the one with the smallest AR difference in log space.
        ar_diffs = np.abs(log_ar - self.log_ars)
        candidate_size_buckets = self.size_buckets_config[np.argsort(ar_diffs, kind='stable')]
        # Find closest size bucket where the number of frames is greater than or equal to the bucket.
        # self.size_buckets was already sorted longest -> shortest frame length
        found = False
        for size_bucket in candidate_size_buckets:
            if is_video and size_bucket[-1] == 1:
                # don't let video be mapped to the image frame bucket
                continue
            if frames >= size_bucket[-1]:
                found = True
                break
        if not found:
            # video not long enough to find any valid frame bucket
            return None
        return size_bucket

    def _process_user_provided_ars(self, ars):
        ar_buckets = set()
        for ar in ars:
            if isinstance(ar, (tuple, list)):
                assert len(ar) == 2
                ar = round(ar[0] / ar[1], 6)
            ar_buckets.add(ar)
        ar_buckets = list(ar_buckets)
        ar_buckets.sort()
        return np.array(ar_buckets)

    def _process_user_provided_resolutions(self, resolutions):
        result = set()
        for res in resolutions:
            if isinstance(res, (tuple, list)):
                assert len(res) == 2
                res = round(math.sqrt(res[0] * res[1]), 6)
            result.add(res)
        result = list(result)
        result.sort()
        return result

    def get_size_bucket_datasets(self):
        if self.use_size_buckets:
            return self.size_bucket_datasets
        result = []
        for ar_bucket_dataset in self.ar_bucket_datasets:
            result.extend(ar_bucket_dataset.get_size_bucket_datasets())
        return result

    def cache_latents(self, map_fn, regenerate_cache=False, caching_batch_size=1):
        print(f'caching latents: {self.path}')
        datasets = self.size_bucket_datasets if self.use_size_buckets else self.ar_bucket_datasets
        for ds in datasets:
            ds.cache_latents(map_fn, regenerate_cache=regenerate_cache, caching_batch_size=caching_batch_size)

    def cache_text_embeddings(self, map_fn, i, regenerate_cache=False, caching_batch_size=1):
        print(f'caching text embeddings: {self.path}')
        datasets = self.size_bucket_datasets if self.use_size_buckets else self.ar_bucket_datasets
        for ds in datasets:
            ds.cache_text_embeddings(map_fn, i, regenerate_cache=regenerate_cache, caching_batch_size=caching_batch_size)

    # New methods for the new caching strategy (delegated to SizeBucketDataset)
    def cache_gt_latents(self, *args, **kwargs):
        for ds in self.size_bucket_datasets:
            ds.cache_gt_latents(*args, **kwargs)

    def cache_reference_features(self, *args, **kwargs):
        for ds in self.size_bucket_datasets:
            ds.cache_reference_features(*args, **kwargs)


class JsonlDirectoryDataset(DirectoryDataset):
    def __init__(self, directory_config, dataset_config, model_name, framerate=None, skip_dataset_validation=False):
        # Call parent's __init__ but override some defaults for JSONL specific behavior
        super().__init__(directory_config, dataset_config, model_name, framerate, skip_dataset_validation)
        
        if 'metadata_file' not in self.directory_config:
            raise ValueError("JsonlDirectoryDataset requires 'metadata_file' in the directory config.")
        
        # Override paths that are not relevant for JSONL-based datasets
        self.mask_path = None
        self.default_mask_file = None
        
        # Ensure size_buckets_config is set from dataset_config if not in directory_config
        if self.size_buckets_config is None:
            self.size_buckets_config = dataset_config.get('size_buckets', None)
            if self.size_buckets_config is None:
                raise ValueError("For JsonlDirectoryDataset, 'size_buckets' must be defined in either directory or global dataset config.")
            self.size_buckets_config.sort(key=lambda t: t[-1], reverse=True)
            self.size_buckets_config = np.array(self.size_buckets_config)
            self.ars = np.array([w / h for w, h, _ in self.size_buckets_config])
            self.log_ars = np.log(self.ars)
        
        # JsonlDirectoryDataset always uses size buckets
        self.use_size_buckets = True
        self.enable_ar_bucket = False # AR buckets are not used with explicit size_buckets

    def cache_metadata(self, regenerate_cache=False):
        metadata_path = self.path / self.directory_config['metadata_file']
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

        metadata_list = []
        with open(metadata_path, 'r') as f:
            for line in f:
                data = json.loads(line)
                # Resolve paths relative to the base path
                gt_path = self.path / data['output_image']
                ref_paths = [self.path / p for p in data['input_images']]
                
                metadata_list.append({
                    'ground_truth_media': str(gt_path),
                    'reference_images': [str(p) for p in ref_paths],
                    'prompt': data['instruction']
                })
        
        metadata_dataset = datasets.Dataset.from_list(metadata_list)
        seed = int(hashlib.md5(str.encode(str(self.path))).hexdigest(), 16) % int(1e9)
        metadata_dataset = metadata_dataset.shuffle(seed=seed)

        def map_fn(example):
            # This map_fn processes a single example from the initial metadata_dataset
            # It determines the size_bucket based on the ground_truth_media
            gt_path = Path(example['ground_truth_media'][0]) # example is batched, so take first item
            
            try:
                if gt_path.suffix in VIDEO_EXTENSIONS:
                    meta = imageio.v3.immeta(gt_path)
                    first_frame = next(imageio.v3.imiter(gt_path))
                    height, width = first_frame.shape[:2]
                    assert self.framerate is not None, "Model framerate is required for video datasets."
                    frames = int(self.framerate * meta['duration'])
                else:
                    pil_img = Image.open(gt_path)
                    width, height = pil_img.size
                    frames = 1
            except Exception as e:
                logger.warning(f'Media file {gt_path} could not be opened, skipping: {e}')
                # Return empty lists for all columns to indicate skipping this example
                return {k: [] for k in example.keys()}

            log_ar = np.log(width / height)
            size_bucket = self._find_closest_size_bucket(log_ar, frames, is_video=(frames > 1))
            if size_bucket is None:
                logger.warning(f'Media file {gt_path} with frames={frames} was skipped as it did not fit any size bucket.')
                return {k: [] for k in example.keys()}

            # Return the original example data along with the determined size_bucket
            return {
                **example,
                'size_bucket': [size_bucket], # Wrap in list because map is batched
            }

        fingerprint = Hasher.hash([metadata_dataset._fingerprint, map_fn])
        print('caching metadata')
        processed_metadata = _map_and_cache(
            metadata_dataset,
            map_fn,
            self.cache_dir,
            cache_file_prefix='metadata/metadata_', # Store in a sub-directory
            new_fingerprint_args=[fingerprint], # Use the map_fn fingerprint
            regenerate_cache=regenerate_cache,
            caching_batch_size=1, # Process one example at a time for metadata
        )

        grouped_metadata = defaultdict(lambda: defaultdict(list))
        for example in processed_metadata:
            # Ensure example is not empty (skipped examples)
            if not example['ground_truth_media']:
                continue
            grouping_key = tuple(example['size_bucket'])
            d = grouped_metadata[grouping_key]
            for k, v in example.items():
                d[k].append(v)

        self.size_bucket_datasets = []
        for size_bucket, metadata in grouped_metadata.items():
            metadata = datasets.Dataset.from_dict(metadata)
            self.size_bucket_datasets.append(
                SizeBucketDataset(metadata, self.directory_config, size_bucket, self.model_name)
            )


class Dataset:
    def __init__(self, dataset_config, model, skip_dataset_validation=False):
        super().__init__()
        self.dataset_config = dataset_config
        self.model = model
        self.model_name = self.model.name
        self.post_init_called = False
        self.eval_quantile = None
        if not skip_dataset_validation:
            self.model.model_specific_dataset_config_validation(self.dataset_config)

        self.directory_datasets = []
        for directory_config in dataset_config['directory']:
            if 'metadata_file' in directory_config:
                dataset_class = JsonlDirectoryDataset
            else:
                dataset_class = DirectoryDataset
            
            directory_dataset = dataset_class(
                directory_config,
                dataset_config, # Pass global dataset_config for size_buckets
                self.model_name,
                framerate=model.framerate,
                skip_dataset_validation=skip_dataset_validation,
            )
            self.directory_datasets.append(directory_dataset)

    def post_init(self, data_parallel_rank, data_parallel_world_size, per_device_batch_size, gradient_accumulation_steps, per_device_batch_size_image):
        self.data_parallel_rank = data_parallel_rank
        self.data_parallel_world_size = data_parallel_world_size
        self.batch_size = per_device_batch_size * gradient_accumulation_steps
        self.batch_size_image = per_device_batch_size_image * gradient_accumulation_steps
        self.global_batch_size = self.data_parallel_world_size * self.batch_size
        self.global_batch_size_image = self.data_parallel_world_size * self.batch_size_image

        datasets_by_size_bucket = defaultdict(list)
        for directory_dataset in self.directory_datasets:
            for size_bucket_dataset in directory_dataset.get_size_bucket_datasets():
                datasets_by_size_bucket[tuple(size_bucket_dataset.size_bucket)].append(size_bucket_dataset)
        self.buckets = []
        for datasets in datasets_by_size_bucket.values():
            self.buckets.append(ConcatenatedBatchedDataset(datasets))

        for bucket in self.buckets:
            bucket.post_init(self.global_batch_size, self.global_batch_size_image)

        iteration_order = []
        for i, bucket in enumerate(self.buckets):
            iteration_order.extend([i]*(len(bucket)))
        shuffle_with_seed(iteration_order, 0)
        cumulative_sums = [0] * len(self.buckets)
        for k, dataset_idx in enumerate(iteration_order):
            iteration_order[k] = (dataset_idx, cumulative_sums[dataset_idx])
            cumulative_sums[dataset_idx] += 1
        self.iteration_order = iteration_order
        self.post_init_called = True

    def __len__(self):
        assert self.post_init_called
        return len(self.iteration_order)

    def __getitem__(self, idx):
        assert self.post_init_called
        i, j = self.iteration_order[idx]
        examples = self.buckets[i][j]
        start_idx = self.data_parallel_rank*self.batch_size
        examples_for_this_dp_rank = examples[start_idx:start_idx+self.batch_size]
        batch = self._collate(examples_for_this_dp_rank)
        return batch

    def _collate(self, examples):
        if not examples:
            return None
        ret = {}
        # Get all keys from the first example, assuming all examples have the same structure
        keys = examples[0].keys()
        for key in keys:
            # Check if the value is a tensor to decide whether to stack
            if torch.is_tensor(examples[0][key]):
                ret[key] = torch.stack([example[key] for example in examples])
            else:
                # If not a tensor, collect as a list (e.g., for prompts)
                ret[key] = [example[key] for example in examples]
        return ret

    def cache_metadata(self, regenerate_cache=False):
        for ds in self.directory_datasets:
            ds.cache_metadata(regenerate_cache=regenerate_cache)

    def cache_gt_latents(self, *args, **kwargs):
        for ds in self.directory_datasets:
            ds.cache_gt_latents(*args, **kwargs)

    def cache_text_embeddings(self, *args, **kwargs):
        for ds in self.directory_datasets:
            ds.cache_text_embeddings(*args, **kwargs)

    def cache_reference_features(self, *args, **kwargs):
        for ds in self.directory_datasets:
            ds.cache_reference_features(*args, **kwargs)


def _cache_fn(datasets, queue, model_fns, num_text_encoders, regenerate_cache, caching_batch_size):
    torch.set_num_threads(1)

    for ds in datasets:
        ds.cache_metadata(regenerate_cache=regenerate_cache)

    # Task 1: Cache GT Latents
    def gt_latents_map_fn(example):
        preprocess_media_file_fn = model_fns['preprocess_media']
        # example['ground_truth_media'] is a list because map is batched
        items = preprocess_media_file_fn(example['ground_truth_media'][0], None, example['size_bucket'][0])
        tensor = items[0][0] # Assuming preprocess_media_file_fn returns list of (tensor, mask)
        parent_conn, child_conn = mp.Pipe(duplex=False)
        queue.put((0, tensor.unsqueeze(0).unsqueeze(2), child_conn)) # VAE task
        result = parent_conn.recv() # Expects {'latents': ...}
        return result

    for ds in datasets:
        ds.cache_gt_latents(gt_latents_map_fn, regenerate_cache=regenerate_cache, caching_batch_size=1)

    # Task 2: Cache Text Embeddings
    for text_encoder_idx in range(num_text_encoders):
        def text_embedding_map_fn(example):
            parent_conn, child_conn = mp.Pipe(duplex=False)
            # example['prompt'] is a list because map is batched
            queue.put((text_encoder_idx + 1, example['prompt'], [False]*len(example['prompt']), child_conn)) # T5 task
            result = parent_conn.recv() # Expects {'text_embeds': ..., 'pooled_embeds': ...}
            return result
        for ds in datasets:
            ds.cache_text_embeddings(text_embedding_map_fn, text_encoder_idx + 1, regenerate_cache=regenerate_cache, caching_batch_size=caching_batch_size)

    # Task 3: Cache Reference Features
    def reference_features_map_fn(example):
        # example['reference_images'] is a list of lists because map is batched
        pil_images = [Image.open(p) for p in example['reference_images'][0]] # Take first item from batched list
        size_bucket = example['size_bucket'][0] # Take first item from batched list
        target_h, target_w = size_bucket[1], size_bucket[0]

        composed_canvas_pil, latent_mask_tensor = process_refimg(pil_images, target_height=target_h, target_width=target_w)
        canvas_tensor = TF.to_tensor(composed_canvas_pil)

        # Send to GPU for encoding (VAE and CLIP)
        vae_parent_conn, vae_child_conn = mp.Pipe(duplex=False)
        clip_parent_conn, clip_child_conn = mp.Pipe(duplex=False)
        queue.put((0, canvas_tensor.unsqueeze(0).unsqueeze(2), vae_child_conn)) # VAE task for ref image (ID 0)
        queue.put((num_text_encoders + 1, canvas_tensor.unsqueeze(0), clip_child_conn)) # CLIP task (ID num_text_encoders + 1)

        ref_latents_dict = vae_parent_conn.recv()
        ref_latents = ref_latents_dict['latents'] # <--- Removed .squeeze(0)
        clip_context_dict = clip_parent_conn.recv()
        clip_context = clip_context_dict['clip_context']

        # Ensure latent_mask_tensor is 5D and has the correct channel dimension (4)
        # Original latent_mask_tensor is [H_latent, W_latent]
        # We need to expand it to [1, 4, 1, H_latent, W_latent] for concatenation
        
        # Step 1: Expand latent_mask_tensor to [1, 1, 1, H_latent, W_latent]
        mask_5d = latent_mask_tensor.unsqueeze(0).unsqueeze(0).unsqueeze(0) # [1, 1, 1, H, W]
        
        # Step 2: Repeat the mask across the channel dimension (4 times)
        # This creates a mask with 4 channels, like the latents
        mask_repeated = mask_5d.repeat(1, 4, 1, 1, 1) # [1, 4, 1, H, W]
        
        # Step 3: Concatenate mask_repeated with ref_latents along dim=1
        # ref_latents is [1, 4, 1, H, W]
        # Resulting y_condition will be [1, 8, 1, H, W]
        y_condition = torch.cat([mask_repeated.to(ref_latents.dtype), ref_latents], dim=1)
        return {'clip_context': clip_context, 'y_condition': y_condition}

    for ds in datasets:
        ds.cache_reference_features(reference_features_map_fn, regenerate_cache=regenerate_cache, caching_batch_size=1)

    queue.put(None)


class DatasetManager:
    def __init__(self, model, regenerate_cache=False, caching_batch_size=1):
        self.model = model
        self.text_encoders = self.model.get_text_encoders()
        # submodels: VAE (0), Text Encoders (1 to num_text_encoders), CLIP (num_text_encoders + 1)
        self.submodels = [self.model.get_vae()] + list(self.text_encoders) + [self.model.get_clip_model()]
        
        self.model_fns = {
            'preprocess_media': self.model.get_preprocess_media_file_fn(),
            'call_vae': self.model.get_call_vae_fn(self.submodels[0]),
            'call_text_encoders': [self.model.get_call_text_encoder_fn(te) for te in self.text_encoders],
            'call_clip': self.model.get_call_clip_fn(self.submodels[-1]) # CLIP is the last submodel
        }

        self.regenerate_cache = regenerate_cache
        self.caching_batch_size = caching_batch_size
        self.datasets = []

    def register(self, dataset):
        self.datasets.append(dataset)

    def cache(self, unload_models=True):
        if is_main_process():
            manager = mp.Manager()
            queue = [manager.Queue()]
        else:
            queue = [None]
        dist.broadcast_object_list(queue, src=0, group=dist.get_world_group())
        queue = queue[0]

        if is_main_process():
            process = mp.Process(
                target=_cache_fn,
                args=(
                    self.datasets,
                    queue,
                    self.model_fns,
                    len(self.text_encoders),
                    self.regenerate_cache,
                    self.caching_batch_size,
                )
            )
            process.start()

        while True:
            task = queue.get()
            if task is None:
                queue.put(None) # Propagate None to other processes
                break
            self._handle_task(task)

        if unload_models:
            for model in self.submodels:
                # Move to meta device to free GPU memory
                model.to('meta')

        dist.barrier()
        if is_main_process():
            process.join()

        # Now load all datasets from cache by calling the map functions with None (to load from disk)
        for ds in self.datasets:
            ds.cache_metadata(regenerate_cache=False) # Always load metadata from disk after caching
            ds.cache_gt_latents(None)
            for i in range(len(self.text_encoders)):
                ds.cache_text_embeddings(None, i + 1)
            ds.cache_reference_features(None)


    @torch.no_grad()
    def _handle_task(self, task):
        task_id = task[0]
        num_text_encoders = len(self.model_fns['call_text_encoders'])
        
        # Determine which submodel to use based on task_id
        if task_id == 0: # VAE task
            submodel_idx = 0
            call_fn = self.model_fns['call_vae']
        elif 1 <= task_id <= num_text_encoders: # Text Encoder task
            submodel_idx = task_id
            call_fn = self.model_fns['call_text_encoders'][task_id - 1]
        elif task_id == num_text_encoders + 1: # CLIP task
            submodel_idx = num_text_encoders + 1 # Index of CLIP in self.submodels
            call_fn = self.model_fns['call_clip']
        else:
            raise ValueError(f"Invalid task ID: {task_id}")

        # Move relevant submodel to CUDA, others to CPU
        if next(self.submodels[submodel_idx].parameters()).device.type != 'cuda':
            for i, submodel in enumerate(self.submodels):
                if i != submodel_idx:
                    submodel.to('cpu')
            self.submodels[submodel_idx].to('cuda')

        # Execute task
        if task_id == 0: # VAE
            tensor, pipe = task[1:]
            results = call_fn(tensor)
        elif 1 <= task_id <= num_text_encoders: # Text Encoders
            caption, is_video, pipe = task[1:]
            results = call_fn(caption, is_video=is_video)
        elif task_id == num_text_encoders + 1: # CLIP
            tensor, pipe = task[1:]
            results = call_fn(tensor)

        # Move results to CPU before sending back through pipe
        results = {k: v.to('cpu') if v is not None else None for k, v in results.items()}
        pipe.send(results)


def split_batch(batch, pieces):
    features, label = batch
    split_size = features[0].size(0) // pieces
    split_features = zip(*(torch.split(tensor, split_size) if tensor is not None else [torch.tensor([])]*pieces for tensor in features))
    split_label = zip(*(torch.split(tensor, split_size) if tensor is not None else [torch.tensor([])]*pieces for tensor in label))
    return list(zip(split_features, split_label))


class PipelineDataLoader:
    def __init__(self, dataset, model_engine, gradient_accumulation_steps, model, num_dataloader_workers=2):
        if len(dataset) == 0:
            raise RuntimeError(
                'Processed dataset was empty. Please check your dataset configuration and paths.'
            )
        self.model = model
        self.dataset = dataset
        self.model_engine = model_engine
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.num_dataloader_workers = num_dataloader_workers
        self.iter_called = False
        self.epoch = 1
        self.num_batches_pulled = 0
        self.next_micro_batch = None
        self.recreate_dataloader = False
        self._create_dataloader()
        self.data = self._pull_batches_from_dataloader()

    def reset(self):
        self.epoch = 1
        self.num_batches_pulled = 0
        self.next_micro_batch = None
        self.data = self._pull_batches_from_dataloader()

    def __iter__(self):
        self.iter_called = True
        return self

    def __len__(self):
        return len(self.dataset) * self.gradient_accumulation_steps

    def __next__(self):
        if self.next_micro_batch is None:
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
        sampler = SkipFirstNSampler(skip_first_n_batches, len(self.dataset)) if skip_first_n_batches else None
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
            if batch is None: continue
            features, label = self.model.prepare_inputs(batch)
            target, mask = label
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
        target = target.to('cuda')

        if model_engine.is_first_stage():
            dist.send(target, dest_rank)
        else:
            dist.recv(target, src_rank)
        return target

    def sync_epoch(self):
        process_group = dist.get_world_group()
        result = [None] * dist.get_world_size(process_group)
        torch.distributed.all_gather_object(result, self.epoch, group=process_group)
        self.epoch = max(result)

    def state_dict(self):
        return {
            'epoch': self.epoch,
            'num_batches_pulled': self.num_batches_pulled,
        }

    def load_state_dict(self, state_dict):
        assert not self.iter_called
        self.epoch = state_dict['epoch']
        self.num_batches_pulled = state_dict['num_batches_pulled'] - 1
        self._create_dataloader(skip_first_n_batches=self.num_batches_pulled)
        self.data = self._pull_batches_from_dataloader()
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
