import os
import copy
import glob
import shutil
import datetime
import time

import tabulate
import torch
import torch.nn.functional as F  # 新增导入
from util.util import makedirs, log_cfg, able, log_msg, get_log_terms, update_log_term
from util.net import trans_state_dict, print_networks, get_timepc, reduce_tensor
from util.net import get_loss_scaler, get_autocast, distribute_bn
from optim.scheduler import get_scheduler
from data import get_loader
from model import get_model
from optim import get_optim
from loss import get_loss_terms
from util.metric import get_evaluator
from timm.data import Mixup

import numpy as np
from torch.nn.parallel import DistributedDataParallel as NativeDDP

import cv2
from PIL import Image

from timm.data.constants import IMAGENET_DEFAULT_MEAN
from timm.data.constants import IMAGENET_DEFAULT_STD
from util.data import rgb_vis

try:
    from apex import amp
    from apex.parallel import DistributedDataParallel as ApexDDP
    from apex.parallel import convert_syncbn_model as ApexSyncBN
except:
    from timm.layers.norm_act import convert_sync_batchnorm as ApexSyncBN
from timm.layers.norm_act import convert_sync_batchnorm as TIMMSyncBN
from timm.utils import dispatch_clip_grad

from ._base_trainer import BaseTrainer
from . import TRAINER

from model.Vis_recon import myVisDecoder
import matplotlib.pyplot as plt
from torchvision import transforms


@TRAINER.register_module
class MYTrainer(BaseTrainer):
    def __init__(self, cfg):
        super(MYTrainer, self).__init__(cfg)

    def set_input(self, inputs):
        self.imgs = inputs['img'].cuda()
        self.depths = inputs['zzz'].cuda()
        self.imgs_mask = inputs['img_mask'].cuda()
        self.cls_name = inputs['cls_name']
        self.anomaly = inputs['anomaly']
        self.bs = self.imgs.shape[0]
        self.img_path = inputs['img_path']

    def forward(self):
        self.feats_t, self.depths_t, self.feats_s, self.depths_s = self.net(self.imgs, self.depths)

    def optimize_parameters(self):
        if self.mixup_fn is not None:
            self.imgs, _ = self.mixup_fn(self.imgs, torch.ones(self.imgs.shape[0], device=self.imgs.device))
            self.depths, _ = self.mixup_fn(self.depths, torch.ones(self.depths.shape[0], device=self.depths.device))
        with self.amp_autocast():
            self.forward()
            # CrossMode
            loss_mse = self.loss_terms['pixel'](self.feats_t, self.depths_s)
            loss_depth_mse = self.loss_terms['pixel'](self.depths_t, self.feats_s)
            loss = loss_mse + loss_depth_mse
        self.backward_term(loss, self.optim)
        update_log_term(self.log_terms.get('pixel'), reduce_tensor(loss, self.world_size).clone().detach().item(), 1,
                        self.master)

    @torch.no_grad()
    def test(self):

        self.reset(isTrain=False)

        reconstruction_data = {
            'rgb_avg_mse': [],
            'depth_avg_mse': [],
            'rgb_normal': [],
            'rgb_anomaly': [],
            'depth_normal': [],
            'depth_anomaly': [],
            'cls_names': [],
            'anomaly_labels': [],
            'rgb_scale_details': [],
            'depth_scale_details': [],
        }

        batch_idx = 0
        test_length = self.cfg.data.test_size
        test_loader = iter(self.test_loader)


        while batch_idx < test_length:
            t1 = get_timepc()
            batch_idx += 1
            test_data = next(test_loader)
            self.set_input(test_data)
            self.forward()

            rgb_avg_mse_array, depth_avg_mse_array, rgb_scale_details, depth_scale_details = self._calculate_multiscale_mse()

            rgb_avg_mse_per_sample = rgb_avg_mse_array
            depth_avg_mse_per_sample = depth_avg_mse_array

            anomaly_labels = self.anomaly.cpu().numpy()

            reconstruction_data['rgb_avg_mse'].extend(rgb_avg_mse_per_sample)
            reconstruction_data['depth_avg_mse'].extend(depth_avg_mse_per_sample)
            reconstruction_data['anomaly_labels'].extend(anomaly_labels)
            reconstruction_data['cls_names'].extend(self.cls_name)
            reconstruction_data['rgb_scale_details'].extend(rgb_scale_details)
            reconstruction_data['depth_scale_details'].extend(depth_scale_details)

            for i in range(len(rgb_avg_mse_per_sample)):
                if anomaly_labels[i] == 0:
                    reconstruction_data['rgb_normal'].append(rgb_avg_mse_per_sample[i])
                    reconstruction_data['depth_normal'].append(depth_avg_mse_per_sample[i])
                else:
                    reconstruction_data['rgb_anomaly'].append(rgb_avg_mse_per_sample[i])
                    reconstruction_data['depth_anomaly'].append(depth_avg_mse_per_sample[i])

            loss_mse = self.loss_terms['pixel'](self.feats_t, self.depths_s)
            loss_depth_mse = self.loss_terms['pixel'](self.depths_t, self.feats_s)
            loss = loss_mse + loss_depth_mse
            update_log_term(self.log_terms.get('pixel'), reduce_tensor(loss, self.world_size).clone().detach().item(),
                            1, self.master)

            t2 = get_timepc()
            update_log_term(self.log_terms.get('batch_t'), t2 - t1, 1, self.master)

            if self.master:
                if batch_idx % self.cfg.logging.test_log_per == 0 or batch_idx == test_length:
                    msg = able(self.progress.get_msg(batch_idx, test_length, 0, 0, prefix=f'Test'), self.master, None)
                    log_msg(self.logger, msg)


        if self.master:
            for key in ['rgb_avg_mse', 'depth_avg_mse', 'rgb_normal', 'rgb_anomaly',
                        'depth_normal', 'depth_anomaly', 'anomaly_labels']:
                reconstruction_data[key] = np.array(reconstruction_data[key])

            analysis_results = self._perform_reconstruction_analysis(reconstruction_data)

            self._display_reconstruction_results(analysis_results)

            self._log_reconstruction_summary(analysis_results)

        return reconstruction_data if self.master else None

    def _calculate_multiscale_mse(self):

        batch_size = self.feats_t[0].shape[0]

        rgb_cross_loss = self.loss_terms['pixel'](self.feats_t, self.depths_s)
        depth_cross_loss = self.loss_terms['pixel'](self.depths_t, self.feats_s)

        rgb_avg_mse_per_sample = (rgb_cross_loss / 3.0).item()
        depth_avg_mse_per_sample = (depth_cross_loss / 3.0).item()


        rgb_avg_mse_array = np.full(batch_size, rgb_avg_mse_per_sample)
        depth_avg_mse_array = np.full(batch_size, depth_avg_mse_per_sample)

        rgb_scale_details = []
        depth_scale_details = []

        for scale_idx in range(len(self.feats_t)):
            scale_rgb_loss = F.mse_loss(self.feats_t[scale_idx], self.depths_s[scale_idx]) * self.loss_terms[
                'pixel'].lam
            scale_depth_loss = F.mse_loss(self.depths_t[scale_idx], self.feats_s[scale_idx]) * self.loss_terms[
                'pixel'].lam

            rgb_scale_details.append(scale_rgb_loss.item())
            depth_scale_details.append(scale_depth_loss.item())

        rgb_scale_details_array = np.tile(rgb_scale_details, (batch_size, 1))
        depth_scale_details_array = np.tile(depth_scale_details, (batch_size, 1))

        return rgb_avg_mse_array, depth_avg_mse_array, rgb_scale_details_array, depth_scale_details_array

    def _perform_reconstruction_analysis(self, data):

        results = {}

        results['basic_stats'] = {
            'total_samples': len(data['rgb_avg_mse']),
            'normal_samples': len(data['rgb_normal']),
            'anomaly_samples': len(data['rgb_anomaly']),

            'rgb_overall_mean': np.mean(data['rgb_avg_mse']),
            'rgb_overall_std': np.std(data['rgb_avg_mse']),
            'rgb_overall_min': np.min(data['rgb_avg_mse']),
            'rgb_overall_max': np.max(data['rgb_avg_mse']),

            'depth_overall_mean': np.mean(data['depth_avg_mse']),
            'depth_overall_std': np.std(data['depth_avg_mse']),
            'depth_overall_min': np.min(data['depth_avg_mse']),
            'depth_overall_max': np.max(data['depth_avg_mse']),
        }

        if len(data['rgb_normal']) > 0 and len(data['rgb_anomaly']) > 0:
            results['normal_vs_anomaly'] = {
                'rgb_normal_mean': np.mean(data['rgb_normal']),
                'rgb_normal_std': np.std(data['rgb_normal']),
                'rgb_anomaly_mean': np.mean(data['rgb_anomaly']),
                'rgb_anomaly_std': np.std(data['rgb_anomaly']),

                'depth_normal_mean': np.mean(data['depth_normal']),
                'depth_normal_std': np.std(data['depth_normal']),
                'depth_anomaly_mean': np.mean(data['depth_anomaly']),
                'depth_anomaly_std': np.std(data['depth_anomaly']),
            }

        if len(data['rgb_scale_details']) > 0:
            rgb_scales = np.array(data['rgb_scale_details'])  # [N, 3]
            depth_scales = np.array(data['depth_scale_details'])  # [N, 3]

            results['scale_analysis'] = {
                'rgb_scale_means': np.mean(rgb_scales, axis=0),
                'rgb_scale_stds': np.std(rgb_scales, axis=0),
                'depth_scale_means': np.mean(depth_scales, axis=0),
                'depth_scale_stds': np.std(depth_scales, axis=0),
            }

        results['second_order'] = {
            'rgb_overall': {
                'variance': np.var(data['rgb_avg_mse']),
                'skewness': self._calculate_skewness(data['rgb_avg_mse']),
                'kurtosis': self._calculate_kurtosis(data['rgb_avg_mse']),
                'cv': np.std(data['rgb_avg_mse']) / np.mean(data['rgb_avg_mse']),
            },
            'depth_overall': {
                'variance': np.var(data['depth_avg_mse']),
                'skewness': self._calculate_skewness(data['depth_avg_mse']),
                'kurtosis': self._calculate_kurtosis(data['depth_avg_mse']),
                'cv': np.std(data['depth_avg_mse']) / np.mean(data['depth_avg_mse']),
            }
        }

        if len(data['rgb_normal']) > 0 and len(data['rgb_anomaly']) > 0:
            results['second_order']['rgb_normal'] = {
                'variance': np.var(data['rgb_normal']),
                'skewness': self._calculate_skewness(data['rgb_normal']),
                'kurtosis': self._calculate_kurtosis(data['rgb_normal']),
                'cv': np.std(data['rgb_normal']) / np.mean(data['rgb_normal']),
            }
            results['second_order']['rgb_anomaly'] = {
                'variance': np.var(data['rgb_anomaly']),
                'skewness': self._calculate_skewness(data['rgb_anomaly']),
                'kurtosis': self._calculate_kurtosis(data['rgb_anomaly']),
                'cv': np.std(data['rgb_anomaly']) / np.mean(data['rgb_anomaly']),
            }
            results['second_order']['depth_normal'] = {
                'variance': np.var(data['depth_normal']),
                'skewness': self._calculate_skewness(data['depth_normal']),
                'kurtosis': self._calculate_kurtosis(data['depth_normal']),
                'cv': np.std(data['depth_normal']) / np.mean(data['depth_normal']),
            }
            results['second_order']['depth_anomaly'] = {
                'variance': np.var(data['depth_anomaly']),
                'skewness': self._calculate_skewness(data['depth_anomaly']),
                'kurtosis': self._calculate_kurtosis(data['depth_anomaly']),
                'cv': np.std(data['depth_anomaly']) / np.mean(data['depth_anomaly']),
            }

        results['correlation'] = {
            'overall_rgb_depth': np.corrcoef(data['rgb_avg_mse'], data['depth_avg_mse'])[0, 1],
        }
        if len(data['rgb_normal']) > 0 and len(data['rgb_anomaly']) > 0:
            results['correlation']['normal_rgb_depth'] = np.corrcoef(data['rgb_normal'], data['depth_normal'])[0, 1]
            results['correlation']['anomaly_rgb_depth'] = np.corrcoef(data['rgb_anomaly'], data['depth_anomaly'])[0, 1]

        return results


    def _calculate_skewness(self, data):
        n = len(data)
        mean = np.mean(data)
        std = np.std(data)
        return np.sum(((data - mean) / std) ** 3) / n

    def _calculate_kurtosis(self, data):
        n = len(data)
        mean = np.mean(data)
        std = np.std(data)
        return np.sum(((data - mean) / std) ** 4) / n - 3


def normalize(pred, max_value=None, min_value=None):
    if max_value is None or min_value is None:
        return (pred - pred.min()) / (pred.max() - pred.min())
    else:
        return (pred - min_value) / (max_value - min_value)


def apply_ad_scoremap(image, scoremap, alpha=0.5):
    np_image = np.asarray(image, dtype=np.float32)
    scoremap = (scoremap * 255).astype(np.uint8)
    scoremap = cv2.applyColorMap(scoremap, cv2.COLORMAP_JET)
    scoremap = cv2.cvtColor(scoremap, cv2.COLOR_BGR2RGB)
    return (alpha * np_image + (1 - alpha) * scoremap).astype(np.uint8)


def visualize_compound(imgs, preds, masks, clsname, batchid):
    # vis_dir = f'runs/vis_{clsname}/'
    max_score = None
    min_score = None
    max_score = preds.max() if not max_score else max_score
    min_score = preds.min() if not min_score else min_score

    for i in range(imgs.shape[0]):
        vis_dir = f'runs/myUniAD_AgentIMASE_eye_vis/vis_{clsname[i]}/'
        os.makedirs(vis_dir, exist_ok=True)

        # read image
        h, w = imgs[i].shape[:2]
        pred = preds[i][:, :, None].repeat(3, 2)
        pred = cv2.resize(pred, (w, h))
        img = imgs[i].permute(2, 0, 1)
        # img = img.permute(2, 0, 1)
        img = rgb_vis(img, mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD)
        filename = f'{clsname[i]}_{batchid}_{i}'

        # self normalize just for analysis
        scoremap_self = apply_ad_scoremap(img, normalize(pred))
        # global normalize
        pred = np.clip(pred, min_score, max_score)
        pred = normalize(pred, max_score, min_score)
        scoremap_global = apply_ad_scoremap(img, pred)

        if masks is not None:
            mask = (masks[i] * 255).astype(np.uint8)[:, :, None].repeat(3, 2)
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            save_path = os.path.join(vis_dir, filename + '.png')
            if mask.sum() == 0:
                scoremap = np.vstack([img, scoremap_global])
            else:
                scoremap = np.vstack([img, mask, scoremap_global, scoremap_self])
        else:
            scoremap = np.vstack([img, scoremap_global, scoremap_self])
            save_path = os.path.join(vis_dir, filename + '.png')

        scoremap = cv2.cvtColor(scoremap.astype(np.uint8), cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_path, scoremap)
        # cv2.imshow("mutil_pic", scoremap)
        # cv2.waitKey(0)