import os
import copy
import glob
import shutil
import datetime
import time

import tabulate
import torch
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

        # # Model instantiation.
        # self.rgb_vis_decoder = myVisDecoder()
        # self.depth_vis_decoder = myVisDecoder()
        #
        #
        # self.rgb_vis_decoder_path = rf'D:/PyWorkspace/crossmodal-feature-mapping-main/checkpoints/checkpoints_VisDecoder/{cfg.data.cls_names}/vis_decoder_{cfg.data.cls_names}_1000ep_8bs.pth'
        # self.depth_vis_decoder_path = rf'D:/PyWorkspace/crossmodal-feature-mapping-main/checkpoints/checkpoints_VisDecoder/{cfg.data.cls_names}/Dvis_decoder_{cfg.data.cls_names}_1000ep_8bs.pth'
        # print(self.rgb_vis_decoder_path)
        #
        # self.rgb_vis_decoder.load_state_dict(torch.load(self.rgb_vis_decoder_path))
        # self.depth_vis_decoder.load_state_dict(torch.load(self.depth_vis_decoder_path))
        #
        # self.rgb_vis_decoder.to('cuda:{}'.format(cfg.local_rank))
        # self.depth_vis_decoder.to('cuda:{}'.format(cfg.local_rank))
        # self.rgb_vis_decoder.eval()
        # self.depth_vis_decoder.eval()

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
            # loss_mse = self.loss_terms['pixel'](self.feats_t, self.feats_s)
            # loss_depth_mse = self.loss_terms['pixel'](self.depths_t, self.depths_s)
            loss_mse = self.loss_terms['pixel'](self.feats_t, self.feats_s)
            loss_depth_mse = self.loss_terms['pixel'](self.depths_t, self.depths_s)
            loss = loss_mse + loss_depth_mse
        self.backward_term(loss, self.optim)
        update_log_term(self.log_terms.get('pixel'), reduce_tensor(loss, self.world_size).clone().detach().item(), 1,
                        self.master)

    # def train(self):
    #     self.reset(isTrain=True)
    #     self.train_loader.sampler.set_epoch(int(self.epoch)) if self.cfg.dist else None
    #     train_length = self.cfg.data.train_size
    #     train_loader = iter(self.train_loader)
    #     while self.epoch < self.epoch_full and self.iter < self.iter_full:
    #         self.scheduler_step(self.iter)
    #         # ---------- data ----------
    #         t1 = get_timepc()
    #         self.iter += 1
    #         train_data = next(train_loader)
    #         self.set_input(train_data)
    #         t2 = get_timepc()
    #         update_log_term(self.log_terms.get('data_t'), t2 - t1, 1, self.master)
    #         # ---------- optimization ----------
    #         self.optimize_parameters()
    #         t3 = get_timepc()
    #         update_log_term(self.log_terms.get('optim_t'), t3 - t2, 1, self.master)
    #         update_log_term(self.log_terms.get('batch_t'), t3 - t1, 1, self.master)
    #         self.cfg.total_time = get_timepc() - self.cfg.task_start_time
    #         self.save_checkpoint()
    #         break
    #         # ---------- log ----------
    #         if self.master:
    #             if self.iter % self.cfg.logging.train_log_per == 0:
    #                 msg = able(self.progress.get_msg(self.iter, self.iter_full, self.iter / train_length,
    #                                                  self.iter_full / train_length), self.master, None)
    #                 log_msg(self.logger, msg)
    #                 if self.writer:
    #                     for k, v in self.log_terms.items():
    #                         self.writer.add_scalar(f'Train/{k}', v.val, self.iter)
    #                     self.writer.flush()
    #         if self.iter % self.cfg.logging.train_reset_log_per == 0:
    #             self.reset(isTrain=True)
    #         # ---------- update train_loader ----------
    #         if self.iter % train_length == 0:
    #             self.epoch += 1
    #             if self.cfg.dist and self.dist_BN != '':
    #                 distribute_bn(self.net, self.world_size, self.dist_BN)
    #             self.optim.sync_lookahead() if hasattr(self.optim, 'sync_lookahead') else None
    #             if self.epoch >= self.cfg.trainer.test_start_epoch or self.epoch % self.cfg.trainer.test_per_epoch == 0:
    #                 self.test()
    #             else:
    #                 self.test_ghost()
    #             self.cfg.total_time = get_timepc() - self.cfg.task_start_time
    #             total_time_str = str(datetime.timedelta(seconds=int(self.cfg.total_time)))
    #             eta_time_str = str(
    #                 datetime.timedelta(seconds=int(self.cfg.total_time / self.epoch * (self.epoch_full - self.epoch))))
    #             log_msg(self.logger,
    #                     f'==> Total time: {total_time_str}\t Eta: {eta_time_str} \tLogged in \'{self.cfg.logdir}\'')
    #             self.save_checkpoint()
    #             self.reset(isTrain=True)
    #             self.train_loader.sampler.set_epoch(int(self.epoch)) if self.cfg.dist else None
    #             train_loader = iter(self.train_loader)
    #     self._finish()

    @torch.no_grad()
    def test(self):
        if self.master:
            if os.path.exists(self.tmp_dir):
                shutil.rmtree(self.tmp_dir)
            os.makedirs(self.tmp_dir, exist_ok=True)
        self.reset(isTrain=False)
        imgs_masks, anomaly_maps, cls_names, anomalys, sample_anomalys, sample_predicts = [], [], [], [], [], []
        batch_idx = 0
        test_length = self.cfg.data.test_size
        test_loader = iter(self.test_loader)
        while batch_idx < test_length:
            # if batch_idx == 10:
            # 	break
            t1 = get_timepc()
            batch_idx += 1
            test_data = next(test_loader)
            self.set_input(test_data)
            self.forward()

            # rgb_recon = self.rgb_vis_decoder(self.feats_s)
            # depth_recon = self.depth_vis_decoder(self.depths_s)
            #
            # self.img_path[0] = self.img_path[0].replace('\\', '/')
            # defect_class_str = self.img_path[0].split('/')[-3]
            # image_name_str = self.img_path[0].split('/')[-1]
            # save_path = f'Recon_visResults/{self.cls_name}_1000ep_8bs/{defect_class_str}'
            #
            # if not os.path.exists(save_path):
            #     os.makedirs(save_path)
            #
            # fig, axs = plt.subplots(2, 2, figsize=(7, 7))
            #
            # denormalize = transforms.Compose([
            #     transforms.Normalize(mean=[0., 0., 0.], std=[1 / 0.229, 1 / 0.224, 1 / 0.225]),
            #     transforms.Normalize(mean=[-0.485, -0.456, -0.406], std=[1., 1., 1.]),
            # ])
            #
            # rgb = denormalize(self.imgs)
            # rgb_recon = denormalize(rgb_recon)
            # depth = denormalize(self.depths)
            # depth_recon = denormalize(depth_recon)
            #
            # os.path.join(save_path, image_name_str)
            #
            # axs[0, 0].imshow(rgb.squeeze().permute(1, 2, 0).cpu().detach().numpy())
            # axs[0, 0].set_title('RGB')
            #
            # axs[0, 1].imshow(rgb_recon.squeeze().permute(1, 2, 0).cpu().detach().numpy())
            # axs[0, 1].set_title('RGB_Recon')
            #
            # axs[1, 0].imshow(depth.squeeze().permute(1, 2, 0).mean(axis=-1).cpu().detach().numpy())
            # axs[1, 0].set_title('Depth')
            #
            # axs[1, 1].imshow(depth_recon.squeeze().permute(1, 2, 0).mean(axis=-1).cpu().detach().numpy())
            # axs[1, 1].set_title('Depth_Recon')
            #
            #
            # # Remove ticks and labels from all subplots
            # for ax in axs.flat:
            #     ax.set_xticks([])
            #     ax.set_yticks([])
            #     ax.set_xticklabels([])
            #     ax.set_yticklabels([])
            #
            # # Adjust the layout and spacing
            # plt.tight_layout()
            #
            # plt.savefig(os.path.join(save_path, image_name_str), dpi=256)

            # loss_mse = self.loss_terms['pixel'](self.feats_t, self.feats_s)
            # loss_depth_mse = self.loss_terms['pixel'](self.depths_t, self.depths_s)
            # CrossMode
            loss_mse = self.loss_terms['pixel'](self.feats_t, self.depths_s)
            loss_depth_mse = self.loss_terms['pixel'](self.depths_t, self.feats_s)
            loss = loss_mse + loss_depth_mse
            update_log_term(self.log_terms.get('pixel'), reduce_tensor(loss, self.world_size).clone().detach().item(),
                            1, self.master)
            # # get anomaly maps
            # anomaly_map, _ = self.evaluator.cal_anomaly_map(self.feats_t, self.feats_s,
            #                                                 [self.imgs.shape[2], self.imgs.shape[3]], uni_am=False,
            #                                                 amap_mode='add', gaussian_sigma=4)
            # anomaly_map_depth, _ = self.evaluator.cal_anomaly_map(self.depths_t, self.depths_s,
            #                                                       [self.imgs.shape[2], self.imgs.shape[3]],
            #                                                       uni_am=False,
            #                                                       amap_mode='add', gaussian_sigma=4)
            # CrossMode
            anomaly_map, _ = self.evaluator.cal_anomaly_map(self.feats_t, self.depths_s,
                                                            [self.imgs.shape[2], self.imgs.shape[3]], uni_am=False,
                                                            amap_mode='add', gaussian_sigma=4)
            anomaly_map_depth, _ = self.evaluator.cal_anomaly_map(self.depths_t, self.feats_s,
                                                                  [self.imgs.shape[2], self.imgs.shape[3]],
                                                                  uni_am=False,
                                                                  amap_mode='add', gaussian_sigma=4)
            anomaly_map = anomaly_map + anomaly_map_depth


            # self.imgs_mask[self.imgs_mask > 0.], self.imgs_mask[self.imgs_mask <= 0.] = 1, 0
            self.imgs_mask[self.imgs_mask > 0.5], self.imgs_mask[self.imgs_mask <= 0.5] = 1, 0

            visualize_compound(self.imgs.permute(0, 2, 3, 1), anomaly_map,
                               self.imgs_mask.squeeze(1).cpu().detach().numpy(), self.cls_name, batch_idx)

            imgs_masks.append(self.imgs_mask.cpu().numpy().astype(int))
            anomaly_maps.append(anomaly_map)
            cls_names.append(np.array(self.cls_name))
            anomalys.append(self.anomaly.cpu().numpy().astype(int))
            t2 = get_timepc()
            update_log_term(self.log_terms.get('batch_t'), t2 - t1, 1, self.master)
            print(f'\r{batch_idx}/{test_length}', end='') if self.master else None
            # ---------- log ----------
            if self.master:
                if batch_idx % self.cfg.logging.test_log_per == 0 or batch_idx == test_length:
                    msg = able(self.progress.get_msg(batch_idx, test_length, 0, 0, prefix=f'Test'), self.master, None)
                    log_msg(self.logger, msg)
        # merge results
        if self.cfg.dist:
            results = dict(imgs_masks=imgs_masks, anomaly_maps=anomaly_maps, cls_names=cls_names, anomalys=anomalys)
            torch.save(results, f'{self.tmp_dir}/{self.rank}.pth', _use_new_zipfile_serialization=False)
            if self.master:
                results = dict(imgs_masks=[], anomaly_maps=[], cls_names=[], anomalys=[])
                valid_results = False
                while not valid_results:
                    results_files = glob.glob(f'{self.tmp_dir}/*.pth')
                    if len(results_files) != self.cfg.world_size:
                        time.sleep(1)
                    else:
                        idx_result = 0
                        while idx_result < self.cfg.world_size:
                            results_file = results_files[idx_result]
                            try:
                                result = torch.load(results_file)
                                for k, v in result.items():
                                    results[k].extend(v)
                                idx_result += 1
                            except:
                                time.sleep(1)
                        valid_results = True
        else:
            results = dict(imgs_masks=imgs_masks, anomaly_maps=anomaly_maps, cls_names=cls_names, anomalys=anomalys)
        if self.master:
            results = {k: np.concatenate(v, axis=0) for k, v in results.items()}
            msg = {}
            for idx, cls_name in enumerate(self.cls_names):
                metric_results = self.evaluator.run(results, cls_name, self.logger)
                msg['Name'] = msg.get('Name', [])
                msg['Name'].append(cls_name)
                avg_act = True if len(self.cls_names) > 1 and idx == len(self.cls_names) - 1 else False
                msg['Name'].append('Avg') if avg_act else None
                # msg += f'\n{cls_name:<10}'
                for metric in self.metrics:
                    metric_result = metric_results[metric] * 100
                    self.metric_recorder[f'{metric}_{cls_name}'].append(metric_result)
                    max_metric = max(self.metric_recorder[f'{metric}_{cls_name}'])
                    max_metric_idx = self.metric_recorder[f'{metric}_{cls_name}'].index(max_metric) + 1
                    msg[metric] = msg.get(metric, [])
                    msg[metric].append(metric_result)
                    msg[f'{metric} (Max)'] = msg.get(f'{metric} (Max)', [])
                    msg[f'{metric} (Max)'].append(f'{max_metric:.3f} ({max_metric_idx:<3d} epoch)')
                    if avg_act:
                        metric_result_avg = sum(msg[metric]) / len(msg[metric])
                        self.metric_recorder[f'{metric}_Avg'].append(metric_result_avg)
                        max_metric = max(self.metric_recorder[f'{metric}_Avg'])
                        max_metric_idx = self.metric_recorder[f'{metric}_Avg'].index(max_metric) + 1
                        msg[metric].append(metric_result_avg)
                        msg[f'{metric} (Max)'].append(f'{max_metric:.3f} ({max_metric_idx:<3d} epoch)')
            msg = tabulate.tabulate(msg, headers='keys', tablefmt="pipe", floatfmt='.3f', numalign="center",
                                    stralign="center", )
            log_msg(self.logger, f'\n{msg}')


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
