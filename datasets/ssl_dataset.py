import torch

from .data_utils import  sample_labeled_data
from .dataset import BasicDataset
from collections import Counter
import torchvision
import numpy as np
from torchvision import transforms
import json
import os

import random

from torch.utils.data import sampler, DataLoader
from torch.utils.data.sampler import BatchSampler
import torch.distributed as dist
from datasets.DistributedProxySampler import DistributedProxySampler

import gc
import sys
import copy
from PIL import Image

#用于计算所有数据的均值和标准差，用于归一化的处理
import torch
import numpy
from tqdm import tqdm
import spectral.io.envi as envi

import albumentations as A
from albumentations.pytorch import ToTensorV2

def accimage_loader(path):
    import accimage
    try:
        return accimage.Image(path)
    except IOError:
        # Potentially a decoding problem, fall back to PIL.Image
        return pil_loader(path)


def pil_loader(path):
    # open path as file to avoid ResourceWarning (https://github.com/python-pillow/Pillow/issues/835)
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('RGB')


def default_loader(path):
    from torchvision import get_image_backend
    if get_image_backend() == 'accimage':
        return accimage_loader(path)
    else:
        return pil_loader(path)


def get_transform(mean, std, train=True,is_ulb=False):
    if train:
        if not is_ulb:
            return A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Normalize(mean, std, always_apply=True),
                ToTensorV2(),
            ])
        else:
            return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.OneOf([
                A.MotionBlur(p=0.5),   # 使用随机大小的内核将运动模糊应用于输入图像。
                A.MedianBlur(blur_limit=3, p=0.2),    # 中值滤波
                A.Blur(blur_limit=3, p=0.2),   # 使用随机大小的内核模糊输入图像。
            ], p=0.5),
            A.OneOf([A.AdvancedBlur(p=0.5), 
                     A.GaussianBlur(p=0.5), 
                     ], p=0.5),
            A.ChannelShuffle(always_apply=True),
            A.Normalize(mean, std, always_apply=True),
            A.RandomGridShuffle(grid=(3, 3), always_apply=True),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Normalize(mean, std, always_apply=True),
            ToTensorV2(),
        ])

def train_val_split(labels, n_labeled_train_percent,random_seed=None):
    if random_seed is not None:
        np.random.seed(random_seed)
    
    labels = np.array(labels)
    train_labeled_idxs = []
    train_unlabeled_idxs = []
    val_idxs = []

    for i in range(10):
        idxs = np.where(labels == i)[0]
        np.random.shuffle(idxs)
        train_labeled_idxs.extend(idxs[:int(len(idxs)*0.7*n_labeled_train_percent)])
        train_unlabeled_idxs.extend(idxs[int(len(idxs)*0.7*n_labeled_train_percent):-int(len(idxs)*0.3)])
        val_idxs.extend(idxs[-int(len(idxs)*0.3):])
    np.random.shuffle(train_labeled_idxs)
    np.random.shuffle(train_unlabeled_idxs)
    np.random.shuffle(val_idxs)

    return np.array(train_labeled_idxs), np.array(train_unlabeled_idxs), np.array(val_idxs)
    
    
class SSL_Dataset:
    """
    SSL_Dataset class gets dataset from torchvision.datasets,
    separates labeled and unlabeled data,
    and return BasicDataset: torch.utils.data.Dataset (see datasets.dataset.py)
    """

    def __init__(self,
                 args,
                 alg='fixmatch',
                 name='cifar10',
                 num_classes=10,
                 n_labeled_train_percent=0.5,
                 seed=None,
                 data_dir='/share/home/tj06072/ldy/semi-supervised learning/process'):
        """
        Args
            alg: SSL algorithms
            name: name of dataset in torchvision.datasets (cifar10, cifar100, svhn, stl10)
            train: True means the dataset is training dataset (default=True)
            num_classes: number of label classes
            data_dir: path of directory, where data is downloaed or stored.
        """
        self.args = args
        self.alg = alg
        self.name = name
        self.num_classes = num_classes
        self.n_labeled_train_percent=n_labeled_train_percent
        self.seed = seed
        self.data_dir = data_dir
        self.data = None
        self.targets = None
        self.test_data = None
        self.test_targets = None
        self.mean = None
        self.std = None
        self.get_data()
    def get_data(self):
        """
        get_data returns data (images) and targets (labels)
        shape of data: B, H, W, C
        shape of labels: B,
        
        """
        
        files = os.listdir(self.data_dir)
        file_names = []
        for i in files:
            file_name, suffix = os.path.splitext(i)#提取文件名（去掉文件扩展名）作为图像名称，并去除重复的图像名称
            file_names.append(file_name)
        file_names.sort()
        image_names = list(dict.fromkeys(file_names))
        spec_data = []
        image_label = []
        for i in tqdm(range(len(image_names)),desc="reading data"):
            image = image_names[i]
            hdr_name = image + '.hdr'
            img_name = image + '.dat'
            png_name = image + '.png'
            spec_data.append(envi.open(os.path.join(self.data_dir,hdr_name), os.path.join(self.data_dir,img_name)).load())
            image_label.append(np.array(Image.open(os.path.join(self.data_dir,png_name))))
        spec_per_blocks = []
        label_per_blocks = []
        for idx in tqdm(range(len(spec_data)-1)):
            image = spec_data[idx]
            mask = image_label[idx]
            for row in range(image.shape[0]//32):
                for column in range(image.shape[1]//32):
                    image_sample = image[row*32:(row+1)*32,column*32:(column+1)*32,:]
                    mask_sample = mask[row*32:(row+1)*32,column*32:(column+1)*32]
                    target = np.zeros(10)
                    for item in np.unique(mask_sample):
                        target[item] = len(mask_sample[mask_sample==item])/(mask_sample.shape[0]*mask_sample.shape[1])
                    if not np.array_equal(np.unique(mask_sample),np.array([0], dtype=np.uint8)):#实验室拍摄的背景光谱被剔除时
                        spec_per_blocks.append(image_sample)
                        label_per_blocks.extend([np.argmax(target)])

        image_18 = spec_data[17][0:7450]#谨记数据提取用14900行之前的数据，其中一半用于训练，一半用于测试
        mask_18 = image_label[17][0:7450]
        for row in range(image_18.shape[0]//32):
            for column in range(image_18.shape[1]//32):
                image_sample = image_18[row*32:(row+1)*32,column*32:(column+1)*32,:]
                mask_sample = mask_18[row*32:(row+1)*32,column*32:(column+1)*32]
                target = np.zeros(10)
                for item in np.unique(mask_sample):
                    target[item] = len(mask_sample[mask_sample==item])/(mask_sample.shape[0]*mask_sample.shape[1])
                spec_per_blocks.append(image_sample)
                label_per_blocks.extend([np.argmax(target)])
        stacked_data = np.vstack(spec_per_blocks)
        mean = []
        std = []
        for i in range(224):
            mean.extend([stacked_data[:,:,i].mean()/255])
            std.extend([stacked_data[:,:,i].std()/255])
        
        
        spec_test_blocks = []
        label_test_blocks = []
        image_test_18 = spec_data[17][7450:14900]#谨记数据提取用14900行之前的数据，其中一半用于训练，一半用于测试
        mask_test_18 = image_label[17][7450:14900]
        for row in range(image_test_18.shape[0]//32):
            for column in range(image_test_18.shape[1]//32):
                image_sample = image_test_18[row*32:(row+1)*32,column*32:(column+1)*32,:]
                mask_sample = mask_test_18[row*32:(row+1)*32,column*32:(column+1)*32]
                target = np.zeros(10)
                for item in np.unique(mask_sample):
                    target[item] = len(mask_sample[mask_sample==item])/(mask_sample.shape[0]*mask_sample.shape[1])
                spec_test_blocks.append(image_sample)
                label_test_blocks.extend([np.argmax(target)])
        #每一类中提取相同数量的有标签数据
        self.data = spec_per_blocks
        self.targets = label_per_blocks
        self.test_data = spec_test_blocks
        self.test_targets = label_test_blocks
        self.mean = mean
        self.std = std
        return spec_per_blocks, label_per_blocks,spec_test_blocks, label_test_blocks,mean,std

    def get_ssl_dset(self, train= True,include_lb_to_ulb=True):
        """
        get_ssl_dset split training samples into labeled and unlabeled samples.
        The labeled data is balanced samples over classes.
        
        Args:
            num_labels: number of labeled data.
            index: If index of np.array is given, labeled data is not randomly sampled, but use index for sampling.
            include_lb_to_ulb: If True, consistency regularization is also computed for the labeled data.
            strong_transform: list of strong transform (RandAugment in FixMatch)
            onehot: If True, the target is converted into onehot vector.
            is_ulb: If True, returned dataset generates a pair of weak and strong augmented images.#仅代表是否是训练集的数据
        Returns:
            BasicDataset (for labeled data), BasicDataset (for unlabeld data)
        """
        # Supervised top line using all data as labeled data.

        train_labeled_idxs, train_unlabeled_idxs, val_idxs = train_val_split(self.targets, self.n_labeled_train_percent,self.seed)
        #抽取有标签和验证集的数据
        lb_data = [self.data[i] for i in train_labeled_idxs]
        lbs = [self.targets[i] for i in train_labeled_idxs]
        val_data = [self.data[i] for i in val_idxs]
        val_lbs = [self.targets[i] for i in val_idxs]
        
        if include_lb_to_ulb:
            ulb_idx = np.array(sorted(list(set(range(len(self.data))) - set(val_idxs)))) # unlabeled_data index of data
            ulb_data = [self.data[i] for i in ulb_idx]
            ulbs = [self.targets[i] for i in ulb_idx]
        else:
            ulb_data = [self.data[i] for i in train_unlabeled_idxs]
            ulbs = [self.targets[i] for i in train_unlabeled_idxs]
        return lb_data,lbs,val_data,val_lbs,ulb_data,ulbs,val_idxs
    def get_basicset(self, train= True,include_lb_to_ulb=True,is_ulb=False,
                     strong_transform=None, onehot=False):
        # print(Counter(ulb_targets.tolist()))
        lb_data,lbs,val_data,val_lbs,ulb_data,ulbs,val_idxs= self.get_ssl_dset(train=train)
        strong_transform = get_transform(self.mean, self.std, True, True)
        if train:
            transform = get_transform(self.mean, self.std, train, False)
            if self.alg == 'fullysupervised':
                lb_idx = np.array(sorted(list(set(range(len(self.data))) - set(val_idxs)))) # unlabeled_data index of data
                lb_data = [self.data[i] for i in lb_idx]
                lbs = [self.targets[i] for i in lb_idx]
                lb_dset = BasicDataset(self.alg, lb_data, lbs, self.num_classes,
                               transform, False, None, onehot)
                return lb_dset
            else:
                lb_dset = BasicDataset(self.alg, lb_data, lbs, self.num_classes,
                               transform, False, None, onehot)

                ulb_dset = BasicDataset(self.alg, ulb_data, ulbs, self.num_classes,
                                transform, True, strong_transform, onehot)
                return lb_dset, ulb_dset
        else:
            transform = get_transform(self.mean, self.std,False, False)
            val_dset = BasicDataset(self.alg, val_data, val_lbs, self.num_classes, transform,
                            False, None, onehot)
            test_dset = BasicDataset(self.alg, self.test_data, self.test_targets, self.num_classes, transform,
                            False, None, onehot)

            return val_dset,test_dset