from mmcv.runner import auto_fp16
import torch
from ..builder import DETECTORS, build_backbone, build_head, build_neck
from torch import nn
from torch.nn import functional as F
import random
import numpy as np
from mmdet.models.backbones import ImageEncoderViT
from mmdet.models.dense_heads import PromptEncoder
from mmdet.utils import get_root_logger
from typing import Any, Dict, List, Tuple
from ..builder import DETECTORS
from ..backbones import ImageEncoderViT
from ..dense_heads import PromptEncoder
from ..roi_heads import OSM_Decoder
from .base import BaseDetector
from mmdet.core import build_sampler
from copy import deepcopy

def generate_random_indices(N):
    # 0到N之间一共有 N+1 个数（包括N）
    # 随机确定选取的个数，范围是 0 到 N+1
    count = random.randint(1, N)
    # 从 [0, N] 内随机选取 count 个不重复的索引
    indices = random.sample(range(0, N), count)
    return indices

def noise(x, mean=0):
    # offset = torch.tensor(torch.rand(x.shape).cuda()*mean, dtype=torch.int)
    offset = torch.rand(x.shape).cuda()*mean
    x[:, :2]-=offset[:, :2]
    x[:, 2:4]+=offset[:, 2:4]
    x[x<0]=0
    x[x>1024]=1024.
    return x

@DETECTORS.register_module()
class DragOSM(BaseDetector):
    mask_threshold: float = 0.0
    image_format: str = "RGB"

    # __init__ 方法:
    # 1. 输入参数:
    #     - image_encoder: 用于将图像编码为图像 embedding 的骨干网络,用于有效地预测掩码。
    #     - prompt_encoder: 用于编码各种类型的输入提示。
    #     - mask_decoder: 根据图像 embedding 和编码的提示预测掩码。
    #     - pixel_mean: 输入图像像素的归一化均值。
    #     - pixel_std: 输入图像像素的归一化标准差。
    # 2. 调用父类初始化。
    # 3. 记录 image_encoder、prompt_encoder 和 mask_decoder。
    # 4. 使用 register_buffer 注册 pixel_mean 和 pixel_std。
    def __init__(
        self,
        image_encoder: ImageEncoderViT,
        prompt_encoder: PromptEncoder,
        mask_decoder: OSM_Decoder,
        pretrained=None,
        train_cfg=None,
        test_cfg=None,
        neck=None,
        sampler=None,
        self_regression=False,
        pixel_mean = [0, 0, 0],
        pixel_std = [1, 1, 1],
        train_stage = 1,
        noise_box=None,
        test_mode='mask',
        mode='of_fr',
        scale_factor = 0.5,
    ) :
        self.mode=mode
        self.test_mode = test_mode
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.self_regression = self_regression
        self.sampler = build_sampler(sampler, context=self) if sampler is not None else None
        """-> None
        SAM predicts object masks from an image and input prompts.

        Arguments:
          image_encoder (ImageEncoderViT): The backbone used to encode the
            image into image embeddings that allow for efficient mask prediction.
          prompt_encoder (PromptEncoder): Encodes various types of input prompts.
          mask_decoder (MaskDecoder): Predicts masks from the image embeddings
            and encoded prompts.
          pixel_mean (list(float)): Mean values for normalizing pixels in the input image.
          pixel_std (list(float)): Std values for normalizing pixels in the input image.
        """
        super().__init__()
        self.scale_factor = scale_factor
        train_stages = {
            1: self.forward_train,
            2: self.forward_train_stage_2,
            'omni':self.forward_train_stage_omni,
            'roof_only':self.forward_test_roof_only,
            'nd_footprint':self.forward_test_denoise_per_footprint,
            'tta_O1':self.forward_test_tta_O1
        }
        test_stages = {
            1: self.forward_test,
            2: self.forward_test_stage_2,
            'omni':self.forward_test_stage_omni,
            'roof_only':self.forward_test_roof_only,
            'nd_footprint':self.forward_test_denoise_per_footprint,
            'tta_O1':self.forward_test_tta_O1
        }


        if neck is not None:
            self.neck = build_neck(neck)
        self.noise_box = noise_box
        if isinstance(image_encoder, nn.Module):
            self.image_encoder = image_encoder
        else:
            self.image_encoder = build_backbone(image_encoder)
        if isinstance(prompt_encoder, nn.Module):
            self.prompt_encoder = prompt_encoder
        else:
            self.prompt_encoder =build_head(prompt_encoder)
        if isinstance(mask_decoder, nn.Module):
            self.mask_decoder = mask_decoder
        else:
            self.mask_decoder = build_head(mask_decoder)
        self.register_buffer("pixel_mean", torch.Tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.Tensor(pixel_std).view(-1, 1, 1), False)
        self.train_stage = train_stage
        self.forward_train = train_stages[train_stage]
        self.forward_test = test_stages[train_stage]
        print(f"DragOSM train_stage: {self.train_stage}, self_regression: {self.self_regression}, scale_factor: {self.scale_factor}")


    # 这个 device 属性返回 pixel_mean 的设备类型。
    # pixel_mean 在 __init__ 方法中使用 register_buffer 注册为 buffer, 它的设备类型由输入图像的设备类型决定。
    # 所以,这个 device 属性返回模型中用于图像处理的设备类型,通常为CPU或GPU。
    @property
    def device(self) :#-> Any
        return self.pixel_mean.device
    def to_tensor(self, masks, device):
        return torch.from_numpy(masks.masks).to(device)

    def get_masks(self, masks, device, size):
        mask = torch.from_numpy(masks.masks).to(device)
        mask = F.interpolate(mask[:,None,:,:], size=size, mode='nearest')
        return mask.squeeze(1)>0

    def offset_name_shift(self, offset, roof_offset, gt_osm_offset):
        items = self.mode.split('_')
        if 'of' in items and 'or' in items:
            return gt_osm_offset, roof_offset

        if 'of' in items and 'fr' in items:
            return gt_osm_offset, offset

        if 'or' in items and 'fr' in items:
            return roof_offset, offset

    def forward_train(self,
                      img,
                      img_metas,
                      gt_bboxes=None,
                      gt_labels=None,
                      gt_bboxes_ignore=None,
                      gt_building_masks=None,
                      gt_masks=None,
                      gt_offsets=None,
                      gt_osm_masks=None,
                      gt_osm_bboxes=None,
                      gt_osm_offsets=None,
                      gt_footprint_masks=None,
                      gt_roof_offsets=None,
                      gt_roof_masks=None,
                      **kwargs):
        assert gt_masks or gt_bboxes
        prompt_len= len(gt_masks[0])
        gt_osm_offsets, gt_offsets = self.offset_name_shift(gt_offsets, gt_roof_offsets, gt_osm_offsets)
        if prompt_len>self.train_cfg['max_num']:
            loc = random.sample(range(0, prompt_len), self.train_cfg['max_num'])
            gt_bboxes[0] = gt_bboxes[0][loc,:]
            gt_labels[0] = gt_labels[0][loc]
            gt_masks[0] = gt_masks[0][loc,:]
            gt_osm_masks[0]=gt_osm_masks[0][loc,:]
            gt_osm_bboxes[0]=gt_osm_bboxes[0][loc,:]
            if gt_osm_offsets is not None:
                gt_osm_offsets[0]=gt_osm_offsets[0][loc,:]
            if gt_footprint_masks is not None:
                gt_footprint_masks[0]=gt_footprint_masks[0][loc,:]
            else:
                gt_footprint_masks = None

            if gt_roof_masks is not None:
                gt_roof_masks[0] = gt_roof_masks[0][loc,:]
            else:
                gt_roof_masks = None

            if gt_building_masks is not None:
                gt_building_masks[0] =  gt_building_masks[0][loc,:]#gt_seg[0][loc,:]
            else:
                gt_building_masks = None
            if gt_offsets is not None:
                gt_offsets = [gt_offsets[0][loc,:]]
        ####### select prompt ########
        prompt_mask = gt_osm_masks

        # roof_box = masks_to_boxes(self.to_tensor(prompt_mask[0], img.device))
        try:
            # roof_points = masks_sample_points(self.to_tensor(prompt_mask[0], img.device),1) # shape: (N,1,2)
            # input_keys = ['box', 'point', 'point_box', 'noise_mask']
            box_c_points = (gt_osm_bboxes[0][:,:2]+gt_osm_bboxes[0][:,2:])/2
            box_c_points = box_c_points.unsqueeze(1)
            # input_keys = ['box', 'noise_mask']
            input_keys = ['noise_mask']
        except:
            input_keys = ['box']

        roof_masks_256= self.get_masks(prompt_mask[0], img.device, (256,256)).float().unsqueeze(0)

        # noise_roof_masks = masks_noise(roof_masks_256.unsqueeze(0).float())
        # noise_foot_masks = masks_noise(roof_masks_256.unsqueeze(0).float())

        for b_i in range(len(img)):
            dict_input = dict()
            # input_image = img[b_i].contiguous()
            # dict_input['image'] = input_image
            input_type = random.choice(input_keys)
            if input_type == 'box':
                dict_input['boxes'] = gt_osm_bboxes#[b_i:b_i+1]
            elif input_type == 'point':
                point_coords = box_c_points
                dict_input['point_coords'] = point_coords
                dict_input['point_labels'] = torch.ones(point_coords.shape[0], device=point_coords.device)[:,None]
            elif input_type == 'noise_mask':
                dict_input['mask_inputs'] = roof_masks_256[b_i:b_i+1]
            elif input_type == 'point_box':
                point_coords = box_c_points
                dict_input['point_coords'] = point_coords
                dict_input['point_labels'] = torch.ones(point_coords.shape[0], device=point_coords.device)[:,None]
                dict_input['boxes'] = gt_osm_bboxes
            else:
                raise NotImplementedError
            # dict_input['original_size'] = img[b_i].shape[:2]
        features = self.image_encoder(img)
        if self.with_neck:
            features = self.neck(features) # [1, 256, 256, 256], [1, 256, 128, 128], [1, 256, 64, 64], [1, 256, 32, 32], [1, 256, 16, 16]
            features = features[2]
        losses = dict()
        if "point_coords" in dict_input:
            points = (dict_input["point_coords"], dict_input["point_labels"])
        else:
            points = None
        sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=points,
                boxes=dict_input.get("boxes", None),
                masks=dict_input.get("mask_inputs", None).squeeze(0).unsqueeze(1) if "mask_inputs" in dict_input else None, # expect (N,1,256,256)
            )
        loss = self.mask_decoder.forward_train(
                image_embeddings=features,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
                gt_offsets=gt_offsets,
                gt_masks=gt_osm_masks,
                gt_building_masks=gt_building_masks,
                gt_osm_bboxes=gt_osm_bboxes,
                gt_osm_offsets=gt_osm_offsets,
                # gt_osm_masks=gt_osm_masks,
                gt_footprint_masks=gt_footprint_masks,
                gt_roof_masks=gt_roof_masks,
                **kwargs
            )
        losses.update(loss)
        return losses
    # prompt boxes
    @auto_fp16()
    def forward_test(self,
                      img,
                      img_metas,
                      gt_bboxes=None,
                      gt_labels=None,
                      gt_bboxes_ignore=None,
                      gt_masks=None,
                      proposals=None,
                      **kwargs):
        return_box=deepcopy(gt_bboxes)
        gt_masks = gt_masks[0].squeeze(0)
        dict_input = dict()
        if self.noise_box is not None:
            gt_bboxes =[ noise(gt_bboxes[0][0], self.noise_box).unsqueeze(0)]
            # val= torch.tensor([item.cpu().detach().numpy() for item in val]).cuda()

        num_prompt = len(gt_bboxes[0][0])
        prompt_ids = list(range(0,num_prompt,1000))

        masks_output = []
        offset_output = []
        osm_offset_output = []

        x = self.image_encoder(img[0])

        for i, prompt_id in enumerate(prompt_ids):
            if i != len(prompt_ids)-1:
                start_id = prompt_id
                end_id = prompt_ids[i+1]
            else:
                start_id = prompt_id
                end_id = num_prompt
            dict_input = dict()

            if self.test_mode == 'mask':
                dict_input['mask_inputs'] = gt_masks[start_id:end_id]
            elif self.test_mode == 'box':
                dict_input['boxes'] = gt_bboxes[0][0][start_id:end_id]
            elif self.test_mode == 'point':
                box_c_points = (gt_bboxes[0][0][start_id:end_id,:2]+gt_bboxes[0][0][start_id:end_id,2:])/2
                box_c_points = box_c_points.unsqueeze(1)
                # dict_input['point_coords'] = box_c_points
                dict_input['point_labels'] = torch.ones(box_c_points.shape[0], device=box_c_points.device)[:,None]
                dict_input['point_coords'] = (box_c_points, dict_input['point_labels'])

            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                    points=dict_input.get("point_coords", None),
                    boxes=dict_input.get("boxes", None),
                    masks=dict_input.get("mask_inputs", None) if "mask_inputs" in dict_input else None,
                )
            offset, osm_offset, masks, mode = self.mask_decoder.forward_test(
                    image_embeddings=x,
                    image_pe=self.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                )
            # masks = self.postprocess_masks(masks, img_metas[0][0]['img_shape'][:2], img_metas[0][0]['ori_shape'][:2])
            scale_factor = img_metas[0][0]['scale_factor']
            masks = self.postprocess_masks(masks, img_metas[0][0]['img_shape'][:2], img_metas[0][0]['ori_shape'][:2])

            foot_offset_list = []
            roof_offset_list = []
            roof_offset_list.append(offset)
            foot_offset_list.append(osm_offset)

            if self.self_regression:
                shifted_roof_masks = dict_input['mask_inputs']
                shifted_foot_masks = dict_input['mask_inputs']
                for i in range(self.self_regression):
                    offset_1 = sum(roof_offset_list)
                    shifted_roof_masks = self.shift_masks(dict_input['mask_inputs'], offset_1/(img_metas[0][0]['img_shape'][0]/256))
                    dict_input['mask_inputs'] = shifted_roof_masks[start_id:end_id]
                    sparse_embeddings, dense_embeddings = self.prompt_encoder(
                        points=dict_input.get("point_coords", None),
                        boxes=dict_input.get("boxes", None),
                        masks=dict_input.get("mask_inputs", None) if "mask_inputs" in dict_input else None,
                    )
                    offset_1, _, _, _ = self.mask_decoder.forward_test(
                        image_embeddings=x,
                        image_pe=self.prompt_encoder.get_dense_pe(),
                        sparse_prompt_embeddings=sparse_embeddings,
                        dense_prompt_embeddings=dense_embeddings,
                    )
                    # roof_offset_list[-1] = roof_offset_list[-1].cpu().numpy()
                    roof_offset_list.append(offset_1)
                # roof_offset_list[-1] = roof_offset_list[-1].cpu().numpy()

                for i in range(self.self_regression):
                    osm_offset_2 = sum(foot_offset_list)
                    shifted_foot_masks = self.shift_masks(dict_input['mask_inputs'], osm_offset_2/(img_metas[0][0]['img_shape'][0]/256))
                    dict_input['mask_inputs'] = shifted_foot_masks[start_id:end_id]
                    sparse_embeddings, dense_embeddings = self.prompt_encoder(
                        points=dict_input.get("point_coords", None),
                        boxes=dict_input.get("boxes", None),
                        masks=dict_input.get("mask_inputs", None) if "mask_inputs" in dict_input else None,
                    )
                    _, osm_offset_2, _, _ = self.mask_decoder.forward_test(
                        image_embeddings=x,
                        image_pe=self.prompt_encoder.get_dense_pe(),
                        sparse_prompt_embeddings=sparse_embeddings,
                        dense_prompt_embeddings=dense_embeddings,
                    )
                    # foot_offset_list[-1] = foot_offset_list[-1]
                    foot_offset_list.append(osm_offset_2)
                # foot_offset_list[-1] = foot_offset_list[-1]

            mean_1st_channels = masks[:, 0:1, :, :]
            mean_2rd_channels = masks[:, 1:2, :, :]
            mean_last_channels = masks[:, 2:3, :, :]
            masks = torch.cat([mean_1st_channels, mean_2rd_channels, mean_last_channels], dim=1)
            masks = masks>self.mask_threshold

            masks_output.append(masks.cpu())
            offset_output.append([offset.cpu().numpy()/scale_factor[0] for offset in roof_offset_list])
            osm_offset_output.append([offset.cpu().numpy()/scale_factor[0] for offset in foot_offset_list])

        masks = torch.cat(masks_output, dim=0) # (N, 3, 1024, 1024) <- [(N, 3, 1024, 1024)]

        if len(osm_offset_output)==1:
            osm_offset = osm_offset_output[0]
            offset = offset_output[0]
        else:
            osm_offset = torch.cat(osm_offset_output, dim=0)
            offset = torch.cat(offset_output, dim=0)
        return return_box[0][0]/scale_factor[0], masks, offset, osm_offset, mode, # [cputensor:[N, 3, 1024, 1024]], [array:(37,2)], [array:(37,2)]

    def postprocess_masks(
        self,
        masks: torch.Tensor,
        input_size: Tuple[int, ...],
        original_size: Tuple[int, ...],
    ) :
        """-> torch.Tensor
        Remove padding and upscale masks to the original image size.

        Arguments:
          masks (torch.Tensor): Batched masks from the mask_decoder,
            in BxCxHxW format.
          input_size (tuple(int, int)): The size of the image input to the
            model, in (H, W) format. Used to remove padding.
          original_size (tuple(int, int)): The original size of the image
            before resizing for input to the model, in (H, W) format.

        Returns:
          (torch.Tensor): Batched masks in BxCxHxW format, where (H, W)
            is given by original_size.
        """
        masks = F.interpolate(
            masks,
            (self.image_encoder.img_size, self.image_encoder.img_size),
            mode="bilinear",
            align_corners=False,
        )
        masks = masks[..., : input_size[0], : input_size[1]]
        masks = F.interpolate(masks, original_size, mode="bilinear", align_corners=False)
        return masks

    @auto_fp16(apply_to=('img', ))
    def forward(self, img, img_metas, return_loss=True, **kwargs):
        """Calls either :func:`forward_train` or :func:`forward_test` depending
        on whether ``return_loss`` is ``True``.

        Note this setting will change the expected inputs. When
        ``return_loss=True``, img and img_meta are single-nested (i.e. Tensor
        and List[dict]), and when ``resturn_loss=False``, img and img_meta
        should be double nested (i.e.  List[Tensor], List[List[dict]]), with
        the outer list indicating test time augmentations.
        """
        if torch.onnx.is_in_onnx_export():
            assert len(img_metas) == 1
            return self.onnx_export(img[0], img_metas[0])

        if return_loss:
            return self.forward_train(img, img_metas, **kwargs)
        else:
            return self.forward_test(img, img_metas, **kwargs)

    def aug_test(self,):
        pass
    def extract_feat(self):
        pass
    def simple_test(self):
        pass
    def shift_masks(self, masks, offsets):
        """
        Shift masks according to offsets.

        Args:
            masks: Tensor of shape (N, 1, H, W)
            offsets: Tensor of shape (N, 2), where each offset is (dx, dy)

        Returns:
            shifted_masks: Tensor of shape (N, 1, H, W)
        """
        N, C, H, W = masks.shape

       # Prepare affine transformation matrices
        theta = torch.zeros(N, 2, 3, device=masks.device)
        theta[:, 0, 0] = 1  # x scaling
        theta[:, 1, 1] = 1  # y scaling
        theta[:, 0, 2] = -offsets[:, 0] * 2 / W  # x translation (normalized)
        theta[:, 1, 2] = -offsets[:, 1] * 2 / H  # y translation (normalized)

        # Generate grids
        grid = F.affine_grid(theta, size=masks.size(), align_corners=True)

        # Sample the masks using the grids
        shifted_masks = F.grid_sample(masks, grid, mode='nearest',
                                    padding_mode='zeros', align_corners=True)

        return shifted_masks

    def forward_train_stage_2(self,
                      img,
                      img_metas,
                      gt_bboxes=None,
                      gt_labels=None,
                      gt_bboxes_ignore=None,
                      gt_building_masks=None,
                      gt_masks=None,
                      gt_offsets=None,
                      gt_osm_masks=None,
                      gt_osm_bboxes=None,
                      gt_osm_offsets=None,
                      gt_footprint_masks=None,
                      gt_roof_masks=None,
                      **kwargs):
        assert gt_masks or gt_bboxes
        prompt_len= len(gt_masks[0])
        # random select gt_osm_masks, gt_footprint_masks
        idxs = generate_random_indices(prompt_len)
        gt_osm_masks = [gt_osm_masks[0][idxs]]
        gt_footprint_masks = [gt_footprint_masks[0][idxs]]


        osm_segmentation = self.mask_decoder.get_masks(gt_osm_masks[0], img, 256/1024).sum(dim=0).unsqueeze(0)>0
        osm_segmentation = osm_segmentation.float()
        osm_segmentation = osm_segmentation.unsqueeze(0) # [1,1,256,256]

        footprint_segmentation = self.mask_decoder.get_masks(gt_footprint_masks[0], img, 256/1024).sum(dim=0).unsqueeze(0)>0# [bitmapmask]
        footprint_segmentation = footprint_segmentation.float() # [1,256,256]

        features = self.image_encoder(img)
        if self.with_neck:
            features = self.neck(features) # [1, 256, 256, 256], [1, 256, 128, 128], [1, 256, 64, 64], [1, 256, 32, 32], [1, 256, 16, 16]
            features = features[2]
        losses = dict()

        sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=osm_segmentation, # expect (N,1,256,256)
            )

        loss = self.mask_decoder.forward_train_stage_2(
                image_embeddings=features,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
                # gt_offsets=gt_offsets,
                gt_masks=osm_segmentation.squeeze(0),
                # gt_building_masks=gt_building_masks,
                # gt_osm_bboxes=gt_osm_bboxes,
                gt_osm_offsets=gt_osm_offsets,
                gt_osm_masks=osm_segmentation,
                gt_footprint_masks= footprint_segmentation,
                # gt_roof_masks=gt_roof_masks,
                **kwargs
            )
        losses.update(loss)
        return losses
    def forward_train_stage_omni(self,
                      img,
                      img_metas,
                      gt_bboxes=None,
                      gt_labels=None,
                      gt_bboxes_ignore=None,
                      gt_building_masks=None,
                      gt_masks=None,
                      gt_offsets=None,
                      gt_osm_masks=None,
                      gt_osm_bboxes=None,
                      gt_osm_offsets=None,
                      gt_roof_offsets=None,
                      gt_footprint_masks=None,
                      gt_roof_masks=None,
                      **kwargs):
        assert gt_masks or gt_bboxes
        gt_osm_offsets, gt_offsets = self.offset_name_shift(gt_offsets, gt_roof_offsets, gt_osm_offsets)
        prompt_len= len(gt_masks[0])
        # random select gt_osm_masks, gt_footprint_masks
        idxs_osm = generate_random_indices(prompt_len)
        gt_osm_masks_osm = [gt_osm_masks[0][idxs_osm]]
        gt_footprint_masks_osm = [gt_footprint_masks[0][idxs_osm]]
        osm_segmentation = self.mask_decoder.get_masks(gt_osm_masks_osm[0], img, 256/1024).sum(dim=0).unsqueeze(0)>0
        osm_segmentation = osm_segmentation.float()
        osm_segmentation = osm_segmentation.unsqueeze(0) # [1,1,256,256]

        footprint_segmentation = self.mask_decoder.get_masks(gt_footprint_masks_osm[0], img, 256/1024).sum(dim=0).unsqueeze(0)>0# [bitmapmask]
        footprint_segmentation = footprint_segmentation.float() # [1,256,256]
        footprint_segmentation = footprint_segmentation.unsqueeze(0)

        if prompt_len>self.train_cfg['max_num']:
            loc = random.sample(range(0, prompt_len), self.train_cfg['max_num'])
            gt_bboxes[0] = gt_bboxes[0][loc,:]
            gt_labels[0] = gt_labels[0][loc]
            gt_masks[0] = gt_masks[0][loc,:]
            gt_osm_masks[0]=gt_osm_masks[0][loc,:]
            gt_osm_bboxes[0]=gt_osm_bboxes[0][loc,:]
            if gt_osm_offsets is not None:
                gt_osm_offsets[0]=gt_osm_offsets[0][loc,:]
            if gt_footprint_masks is not None:
                gt_footprint_masks[0]=gt_footprint_masks[0][loc,:]
            else:
                gt_footprint_masks = None

            if gt_roof_masks is not None:
                gt_roof_masks[0] = gt_roof_masks[0][loc,:]
            else:
                gt_roof_masks = None

            if gt_building_masks is not None:
                gt_building_masks[0] =  gt_building_masks[0][loc,:]#gt_seg[0][loc,:]
            else:
                gt_building_masks = None
            if gt_offsets is not None:
                gt_offsets[0] = gt_offsets[0][loc,:]


        features = self.image_encoder(img)
        if self.with_neck:
            features = self.neck(features) # [1, 256, 256, 256], [1, 256, 128, 128], [1, 256, 64, 64], [1, 256, 32, 32], [1, 256, 16, 16]
            features = features[2]
        losses = dict()

        sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=osm_segmentation, # expect (N,1,256,256)
            )

        footprint_ins = self.mask_decoder.get_masks(gt_footprint_masks[0], img, 256/1024)>0# [bitmapmask]
        footprint_ins = footprint_ins.float() # [1,256,256]
        # footprint_ins = footprint_ins.unsqueeze(1)
        sparse_embeddings_foot, dense_embeddings_foot = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=footprint_ins.unsqueeze(1), # expect (N,1,256,256)
            )
        loss = self.mask_decoder.forward_train_stage_2(
                image_embeddings=features,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
                multimask_output=False,
                # gt_offsets=gt_offsets,
                gt_masks=osm_segmentation.squeeze(0),
                # gt_building_masks=gt_building_masks,
                # gt_osm_bboxes=gt_osm_bboxes,
                gt_osm_offsets=gt_osm_offsets,
                gt_osm_masks=osm_segmentation,
                gt_footprint_masks= footprint_segmentation.squeeze(0),
                # gt_roof_masks=gt_roof_masks,
                **kwargs
            )

        foot_loss = self.mask_decoder.forward_train_stage_omni(
                image_embeddings=features,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings_foot,
                dense_prompt_embeddings=dense_embeddings_foot,
                multimask_output=False,
                gt_masks=gt_footprint_masks,
                gt_offsets = gt_offsets,
                gt_footprint_masks= gt_footprint_masks,
                gt_building_masks=gt_building_masks,
                gt_roof_masks=gt_roof_masks,
                **kwargs
            )

        losses.update(loss)
        losses.update(foot_loss)
        return losses
    @auto_fp16()
    def forward_test_stage_2(self,
                      img,
                      img_metas,
                      gt_bboxes=None,
                      gt_labels=None,
                      gt_bboxes_ignore=None,
                      gt_masks=None,
                      proposals=None,
                      **kwargs):
        return_box=deepcopy(gt_bboxes)
        # gt_masks = gt_masks[0].squeeze(0)
        osm_segmentation = gt_masks[0].squeeze(0).sum(dim=0).unsqueeze(0)>0
        osm_segmentation = osm_segmentation.float()
        dict_input = dict()
        if self.noise_box is not None:
            gt_bboxes =[ noise(gt_bboxes[0][0], self.noise_box).unsqueeze(0)]
            # val= torch.tensor([item.cpu().detach().numpy() for item in val]).cuda()

        num_prompt = len(gt_bboxes[0][0])

        masks_output = []
        offset_output = []
        osm_offset_output = []

        x = self.image_encoder(img[0])
        sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=osm_segmentation, # expect (N,1,256,256)
            )
        offset, osm_offset, masks, mode = self.mask_decoder.forward_test(
                    image_embeddings=x,
                    image_pe=self.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                )
            # masks = self.postprocess_masks(masks, img_metas[0][0]['img_shape'][:2], img_metas[0][0]['ori_shape'][:2])
        scale_factor = img_metas[0][0]['scale_factor']
        masks = self.postprocess_masks(masks, img_metas[0][0]['img_shape'][:2], img_metas[0][0]['ori_shape'][:2])
        masks = masks>self.mask_threshold

        if not self.self_regression:
            # copy n osm_offset
            mean_1st_channels = masks[:, 0:1, :, :]
            mean_2rd_channels = masks[:, 1:2, :, :]
            mean_last_channels = masks[:, 2:3, :, :]
            masks = masks>self.mask_threshold
            masks = torch.cat([mean_1st_channels, mean_2rd_channels, mean_last_channels], dim=1)
            masks = masks>self.mask_threshold
            # cpu
            masks = masks.cpu()

            offset = [offset.cpu().numpy()/scale_factor[0]]
            osm_offset = [osm_offset.cpu().numpy()/scale_factor[0]]
            # copy num_prompt times of offset and osm_offset
            offset = [np.repeat(offset[0],num_prompt,axis=0)]
            osm_offset = [np.repeat(osm_offset[0],num_prompt,axis=0)]
            masks = np.repeat(masks,num_prompt,axis=0)
            return return_box[0][0]/scale_factor[0], masks, offset, osm_offset, mode,
        foot_offset_list = []
        roof_offset_list = []
        roof_offset_list.append(offset)
        foot_offset_list.append(osm_offset)

        dict_input['mask_inputs'] = osm_segmentation
        for i in range(self.self_regression):
            osm_offset_2 = sum(foot_offset_list)
            shifted_foot_masks = self.shift_masks(dict_input['mask_inputs'], osm_offset_2/(img_metas[0][0]['img_shape'][0]/256))
            dict_input['mask_inputs'] = shifted_foot_masks
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=dict_input.get("mask_inputs", None) if "mask_inputs" in dict_input else None,
            )
            _, osm_offset_2, _, _ = self.mask_decoder.forward_test(
                image_embeddings=x,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
            )
            # foot_offset_list[-1] = foot_offset_list[-1]
            foot_offset_list.append(osm_offset_2)
                # foot_offset_list[-1] = foot_offset_list[-1]

            mean_1st_channels = masks[:, 0:1, :, :]
            mean_2rd_channels = masks[:, 1:2, :, :]
            mean_last_channels = masks[:, 2:3, :, :]
            masks = torch.cat([mean_1st_channels, mean_2rd_channels, mean_last_channels], dim=1)
            masks = masks>self.mask_threshold

            masks_output.append(masks.cpu())

        if self.self_regression:
            masks = torch.cat(masks_output, dim=0)

        offset = sum(roof_offset_list)
        osm_offset = sum(foot_offset_list)
        offset = [offset.cpu().numpy()/scale_factor[0]]
        osm_offset = [osm_offset.cpu().numpy()/scale_factor[0]]
        # copy num_prompt times of offset and osm_offset
        offset = [np.repeat(offset[0],num_prompt,axis=0)]
        osm_offset = [np.repeat(osm_offset[0],num_prompt,axis=0)]
        masks = np.repeat(masks,num_prompt,axis=0)
        return return_box[0][0]/scale_factor[0], masks, offset, osm_offset, mode

    @auto_fp16()
    def forward_test_stage_omni(self,
                      img,
                      img_metas,
                      gt_bboxes=None,
                      gt_labels=None,
                      gt_bboxes_ignore=None,
                      gt_masks=None,
                      proposals=None,
                      **kwargs):

        return_box=deepcopy(gt_bboxes)
        # gt_masks = gt_masks[0].squeeze(0)
        osm_segmentation = gt_masks[0].squeeze(0).sum(dim=0).unsqueeze(0)>0
        osm_segmentation = osm_segmentation.float()
        dict_input = dict()
        if self.noise_box is not None:
            gt_bboxes =[ noise(gt_bboxes[0][0], self.noise_box).unsqueeze(0)]
            # val= torch.tensor([item.cpu().detach().numpy() for item in val]).cuda()

        num_prompt = len(gt_bboxes[0][0])

        masks_output = []
        offset_output = []
        osm_offset_output = []

        x = self.image_encoder(img[0])
        sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=osm_segmentation, # expect (N,1,256,256)
            )
        offset, osm_offset, masks, mode = self.mask_decoder.forward_test(
                    image_embeddings=x,
                    image_pe=self.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                )
            # masks = self.postprocess_masks(masks, img_metas[0][0]['img_shape'][:2], img_metas[0][0]['ori_shape'][:2])
        scale_factor = img_metas[0][0]['scale_factor']
        masks = self.postprocess_masks(masks, img_metas[0][0]['img_shape'][:2], img_metas[0][0]['ori_shape'][:2])
        masks = masks>self.mask_threshold

        if not self.self_regression:
            osm_offsets = osm_offset.repeat(num_prompt,1)
            footprints_masks = self.shift_masks(gt_masks[0].squeeze(0), osm_offsets/(img_metas[0][0]['img_shape'][0]/256))
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=footprints_masks,
            )
            offsets, _, _, mode = self.mask_decoder.forward_test(
                image_embeddings=x,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
            )
            offsets = offsets.cpu().numpy()/scale_factor[0]
            mean_1st_channels = masks[:, 0:1, :, :]
            mean_2rd_channels = masks[:, 1:2, :, :]
            mean_last_channels = masks[:, 2:3, :, :]
            masks = masks>self.mask_threshold
            masks = torch.cat([mean_1st_channels, mean_2rd_channels, mean_last_channels], dim=1)
            masks = masks>self.mask_threshold
            # cpu
            masks = masks.cpu()

            # offset = [offset.cpu().numpy()/scale_factor[0]]
            osm_offsets = osm_offsets.cpu().numpy()/scale_factor[0]
            # copy num_prompt times of offset and osm_offset
            # offset = [np.repeat(offset[0],num_prompt,axis=0)]
            # osm_offset = [np.repeat(osm_offset[0],num_prompt,axis=0)]
            masks = np.repeat(masks,num_prompt,axis=0)
            return return_box[0][0]/scale_factor[0], masks, [offsets], [osm_offsets], mode
        foot_offset_list = []
        # roof_offset_list = []
        # roof_offset_list.append(offset)
        foot_offset_list.append(osm_offset)

        dict_input['mask_inputs'] = osm_segmentation # (1, 1, 256, 256)
        for i in range(self.self_regression):
            osm_offset_2 = sum(foot_offset_list)
            shifted_foot_masks = self.shift_masks(osm_segmentation, osm_offset_2/(img_metas[0][0]['img_shape'][0]/256))
            dict_input['mask_inputs'] = shifted_foot_masks
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=dict_input.get("mask_inputs", None) if "mask_inputs" in dict_input else None,
            )
            _, osm_offset_2, _, _ = self.mask_decoder.forward_test(
                image_embeddings=x,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
            )
            # foot_offset_list[-1] = foot_offset_list[-1]
            osm_offset_2 = osm_offset_2*(self.scale_factor**(i+1))
            foot_offset_list.append(osm_offset_2)
                # foot_offset_list[-1] = foot_offset_list[-1]

            mean_1st_channels = masks[:, 0:1, :, :]
            mean_2rd_channels = masks[:, 1:2, :, :]
            mean_last_channels = masks[:, 2:3, :, :]
            masks = torch.cat([mean_1st_channels, mean_2rd_channels, mean_last_channels], dim=1)
            masks = masks>self.mask_threshold

            masks_output.append(masks.cpu())
        osm_offset = sum(foot_offset_list)
        osm_offsets = osm_offset.repeat(num_prompt,1)
        footprints_masks = self.shift_masks(gt_masks[0].squeeze(0), osm_offsets/(img_metas[0][0]['img_shape'][0]/256))
        sparse_embeddings, dense_embeddings = self.prompt_encoder(
            points=None,
            boxes=None,
            masks=footprints_masks,
        )

        offsets, _, _, mode = self.mask_decoder.forward_test(
            image_embeddings=x,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
        )
        if self.self_regression:
            masks = torch.cat(masks_output, dim=0)
        osm_offsets = osm_offsets.cpu().numpy()/scale_factor[0]
        offsets = offsets.cpu().numpy()/scale_factor[0]
        foot_offset_list = np.array([foot_offset[0].cpu().numpy()/scale_factor[0] for foot_offset in foot_offset_list])
        # offset = sum(roof_offset_list)
        # osm_offset = sum(foot_offset_list)
        # offset = [offset.cpu().numpy()/scale_factor[0]]
        # osm_offset = [osm_offset.cpu().numpy()/scale_factor[0]]
        # # copy num_prompt times of offset and osm_offset
        # offset = [np.repeat(offset[0],num_prompt,axis=0)]
        # osm_offset = [np.repeat(osm_offset[0],num_prompt,axis=0)]
        masks = np.repeat(masks,num_prompt,axis=0)
        # if you need the translation of the footprint, you can return foot_offset_list
        return return_box[0][0]/scale_factor[0], masks, [offsets], [osm_offsets], mode, [foot_offset_list]

    @auto_fp16()
    def forward_test_tta_O1(self,
                      img,
                      img_metas,
                      gt_bboxes=None,
                      gt_labels=None,
                      gt_bboxes_ignore=None,
                      gt_masks=None,
                      proposals=None,
                      **kwargs):
        return_box=deepcopy(gt_bboxes)
        # gt_masks = gt_masks[0].squeeze(0)
        osm_segmentation = gt_masks[0].squeeze(0).sum(dim=0).unsqueeze(0)>0
        osm_segmentation = osm_segmentation.float()
        dict_input = dict()
        if self.noise_box is not None:
            gt_bboxes =[ noise(gt_bboxes[0][0], self.noise_box).unsqueeze(0)]
            # val= torch.tensor([item.cpu().detach().numpy() for item in val]).cuda()

        num_prompt = len(gt_bboxes[0][0])

        masks_output = []
        offset_output = []
        osm_offset_output = []

        x = self.image_encoder(img[0])
        sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=osm_segmentation, # expect (N,1,256,256)
            )
        offset, osm_offset, masks, mode = self.mask_decoder.forward_test(
                    image_embeddings=x,
                    image_pe=self.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                )
            # masks = self.postprocess_masks(masks, img_metas[0][0]['img_shape'][:2], img_metas[0][0]['ori_shape'][:2])
        scale_factor = img_metas[0][0]['scale_factor']
        masks = self.postprocess_masks(masks, img_metas[0][0]['img_shape'][:2], img_metas[0][0]['ori_shape'][:2])
        masks = masks>self.mask_threshold

        if not self.self_regression:
            assert self.self_regression>0, "self_regression step must be setted larger than 1"
            osm_offsets = osm_offset.repeat(num_prompt,1)
            footprints_masks = self.shift_masks(gt_masks[0].squeeze(0), osm_offsets/(img_metas[0][0]['img_shape'][0]/256))
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=footprints_masks,
            )
            offsets, _, _, mode = self.mask_decoder.forward_test(
                image_embeddings=x,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
            )
            offsets = offsets.cpu().numpy()/scale_factor[0]
            mean_1st_channels = masks[:, 0:1, :, :]
            mean_2rd_channels = masks[:, 1:2, :, :]
            mean_last_channels = masks[:, 2:3, :, :]
            masks = masks>self.mask_threshold
            masks = torch.cat([mean_1st_channels, mean_2rd_channels, mean_last_channels], dim=1)
            masks = masks>self.mask_threshold
            # cpu
            masks = masks.cpu()

            # offset = [offset.cpu().numpy()/scale_factor[0]]
            osm_offsets = osm_offsets.cpu().numpy()/scale_factor[0]
            # copy num_prompt times of offset and osm_offset
            # offset = [np.repeat(offset[0],num_prompt,axis=0)]
            # osm_offset = [np.repeat(osm_offset[0],num_prompt,axis=0)]
            masks = np.repeat(masks,num_prompt,axis=0)
            return return_box[0][0]/scale_factor[0], masks, [offsets], [osm_offsets], mode
        foot_offset_list = []
        foot_offset_list.append(osm_offset*self.scale_factor) # scale_factor is used to control the offset step size

        dict_input['mask_inputs'] = osm_segmentation # (1, 1, 256, 256)

        o1_list = []
        for i in range(self.self_regression):
            osm_offset_2 = sum(foot_offset_list)
            o1_list.append(osm_offset_2.cpu().numpy()/scale_factor[0])
            shifted_foot_masks = self.shift_masks(osm_segmentation, osm_offset_2/(img_metas[0][0]['img_shape'][0]/256))
            dict_input['mask_inputs'] = shifted_foot_masks
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=dict_input.get("mask_inputs", None) if "mask_inputs" in dict_input else None,
            )
            _, osm_offset_2, _, _ = self.mask_decoder.forward_test(
                image_embeddings=x,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
            )

            # foot_offset_list[-1] = foot_offset_list[-1]
            osm_offset_2 = osm_offset_2*self.scale_factor
            foot_offset_list.append(osm_offset_2)
                # foot_offset_list[-1] = foot_offset_list[-1]

            mean_1st_channels = masks[:, 0:1, :, :]
            mean_2rd_channels = masks[:, 1:2, :, :]
            mean_last_channels = masks[:, 2:3, :, :]
            masks = torch.cat([mean_1st_channels, mean_2rd_channels, mean_last_channels], dim=1)
            masks = masks>self.mask_threshold

            masks_output.append(masks.cpu())
        osm_offset = sum(foot_offset_list)

        osm_offsets = osm_offset.repeat(num_prompt,1)
        footprints_masks = self.shift_masks(gt_masks[0].squeeze(0), osm_offsets/(img_metas[0][0]['img_shape'][0]/256))
        sparse_embeddings, dense_embeddings = self.prompt_encoder(
            points=None,
            boxes=None,
            masks=footprints_masks,
        )
        # osm_offsets = osm_offsets.cpu().numpy()/scale_factor[0]
        offsets, _, _, mode = self.mask_decoder.forward_test(
            image_embeddings=x,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
        )
        if self.self_regression:
            masks = torch.cat(masks_output, dim=0)

        offsets = offsets.cpu().numpy()/scale_factor[0]
        foot_offset_list = np.array([foot_offset[0].cpu().numpy()/scale_factor[0] for foot_offset in foot_offset_list])
        osm_offset = sum(o1_list)/len(o1_list) ## 懒得改了，你可以做的更好，把这个挪到dragfoot2roof那一步之前, 但最前面用scale除那里记得也改一下
        osm_offsets = np.repeat(osm_offset, num_prompt, axis=0)
        # osm_offsets = osm_offsets.repeat(num_prompt,1)
        masks = np.repeat(masks,num_prompt,axis=0)

        return return_box[0][0]/scale_factor[0], masks, [offsets], [osm_offsets], mode, [foot_offset_list]

    def O1_results(self, foot_offset_list):
        """
        # Assume foot_offset_list is a list of tensors, each tensor is of shape (1, 2),
        由foot_offset_list增量组成的offset路径在围绕着均值中心转圆圈，该函数用于通过这个foot_offset_list求出最终的offset到圆圈中心的结果。
        """
        points = [sum(foot_offset_list[:n]) for n in range(len(foot_offset_list))]


        return sum(points)/len(points)

    @auto_fp16()
    def forward_test_denoise_per_footprint(self,
                      img,
                      img_metas,
                      gt_bboxes=None,
                      gt_labels=None,
                      gt_bboxes_ignore=None,
                      gt_masks=None,
                      proposals=None,
                      **kwargs):

        return_box=deepcopy(gt_bboxes)
        # gt_masks = gt_masks[0].squeeze(0)
        osm_segmentation = gt_masks[0].squeeze(0)

        dict_input = dict()
        if self.noise_box is not None:
            gt_bboxes =[ noise(gt_bboxes[0][0], self.noise_box).unsqueeze(0)]
            # val= torch.tensor([item.cpu().detach().numpy() for item in val]).cuda()

        num_prompt = len(gt_bboxes[0][0])

        masks_output = []
        offset_output = []
        osm_offset_output = []

        x = self.image_encoder(img[0])
        sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=osm_segmentation, # expect (N,1,256,256)
            )
        offset, osm_offset, masks, mode = self.mask_decoder.forward_test(
                    image_embeddings=x,
                    image_pe=self.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                )
            # masks = self.postprocess_masks(masks, img_metas[0][0]['img_shape'][:2], img_metas[0][0]['ori_shape'][:2])
        scale_factor = img_metas[0][0]['scale_factor']
        # masks = self.postprocess_masks(masks, img_metas[0][0]['img_shape'][:2], img_metas[0][0]['ori_shape'][:2])
        # masks = masks>self.mask_threshold

        if not self.self_regression:
            osm_offsets = osm_offset
            footprints_masks = self.shift_masks(gt_masks[0].squeeze(0), osm_offsets/(img_metas[0][0]['img_shape'][0]/256))
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=footprints_masks,
            )
            offsets, _, _, mode = self.mask_decoder.forward_test(
                image_embeddings=x,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
            )
            offsets = offsets.cpu().numpy()/scale_factor[0]
            mean_1st_channels = masks[:, 0:1, :, :]
            mean_2rd_channels = masks[:, 1:2, :, :]
            mean_last_channels = masks[:, 2:3, :, :]
            masks = masks>self.mask_threshold
            masks = torch.cat([mean_1st_channels, mean_2rd_channels, mean_last_channels], dim=1)
            masks = masks>self.mask_threshold
            # cpu
            masks = masks.cpu()

            # offset = [offset.cpu().numpy()/scale_factor[0]]
            osm_offsets = osm_offsets.cpu().numpy()/scale_factor[0]
            # copy num_prompt times of offset and osm_offset
            # offset = [np.repeat(offset[0],num_prompt,axis=0)]
            # osm_offset = [np.repeat(osm_offset[0],num_prompt,axis=0)]
            masks = np.repeat(masks,num_prompt,axis=0)
            return return_box[0][0]/scale_factor[0], masks, [offsets], [osm_offsets], mode
        foot_offset_list = []
        # roof_offset_list = []
        # roof_offset_list.append(offset)
        foot_offset_list.append(osm_offset)

        # dict_input['mask_inputs'] = osm_segmentation # (1, 1, 256, 256)
        for i in range(self.self_regression):
            osm_offset_2 = sum(foot_offset_list)
            shifted_foot_masks = self.shift_masks(osm_segmentation, osm_offset_2/(img_metas[0][0]['img_shape'][0]/256))
            dict_input['mask_inputs'] = shifted_foot_masks
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=dict_input.get("mask_inputs", None) if "mask_inputs" in dict_input else None,
            )
            _, osm_offset_2, _, _ = self.mask_decoder.forward_test(
                image_embeddings=x,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
            )
            # foot_offset_list[-1] = foot_offset_list[-1]
            osm_offset_2 = osm_offset_2*(self.scale_factor**(i+1))
            foot_offset_list.append(osm_offset_2)
                # foot_offset_list[-1] = foot_offset_list[-1]

            mean_1st_channels = masks[:, 0:1, :, :]
            mean_2rd_channels = masks[:, 1:2, :, :]
            mean_last_channels = masks[:, 2:3, :, :]
            masks = torch.cat([mean_1st_channels, mean_2rd_channels, mean_last_channels], dim=1)
            masks = masks>self.mask_threshold

            masks_output.append(masks.cpu())
        osm_offset = sum(foot_offset_list)
        osm_offsets = osm_offset
        footprints_masks = self.shift_masks(gt_masks[0].squeeze(0), osm_offsets/(img_metas[0][0]['img_shape'][0]/256))
        sparse_embeddings, dense_embeddings = self.prompt_encoder(
            points=None,
            boxes=None,
            masks=footprints_masks,
        )

        offsets, _, _, mode = self.mask_decoder.forward_test(
            image_embeddings=x,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
        )
        if self.self_regression:
            masks = torch.cat(masks_output, dim=0)
        osm_offsets = osm_offsets.cpu().numpy()/scale_factor[0]
        offsets = offsets.cpu().numpy()/scale_factor[0]
        # offset = sum(roof_offset_list)
        # osm_offset = sum(foot_offset_list)
        # offset = [offset.cpu().numpy()/scale_factor[0]]
        # osm_offset = [osm_offset.cpu().numpy()/scale_factor[0]]
        # # copy num_prompt times of offset and osm_offset
        # offset = [np.repeat(offset[0],num_prompt,axis=0)]
        # osm_offset = [np.repeat(osm_offset[0],num_prompt,axis=0)]
        masks = np.repeat(masks,num_prompt,axis=0)
        return return_box[0][0]/scale_factor[0], masks, [offsets], [osm_offsets], mode

    @auto_fp16()
    def forward_test_roof_only(self,
                      img,
                      img_metas,
                      gt_bboxes=None,
                      gt_labels=None,
                      gt_bboxes_ignore=None,
                      gt_masks=None,
                      proposals=None,
                      **kwargs):

        return_box=deepcopy(gt_bboxes)
        # gt_masks = gt_masks[0].squeeze(0)
        osm_segmentation = gt_masks[0].squeeze(0).sum(dim=0).unsqueeze(0)>0
        osm_segmentation = osm_segmentation.float()
        dict_input = dict()
        if self.noise_box is not None:
            gt_bboxes =[ noise(gt_bboxes[0][0], self.noise_box).unsqueeze(0)]
            # val= torch.tensor([item.cpu().detach().numpy() for item in val]).cuda()

        num_prompt = len(gt_bboxes[0][0])

        x = self.image_encoder(img[0])
        sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=osm_segmentation, # expect (N,1,256,256)
            )
        offset, osm_offset, masks, mode = self.mask_decoder.forward_test(
                    image_embeddings=x,
                    image_pe=self.prompt_encoder.get_dense_pe(),
                    sparse_prompt_embeddings=sparse_embeddings,
                    dense_prompt_embeddings=dense_embeddings,
                )
            # masks = self.postprocess_masks(masks, img_metas[0][0]['img_shape'][:2], img_metas[0][0]['ori_shape'][:2])
        scale_factor = img_metas[0][0]['scale_factor']
        masks = self.postprocess_masks(masks, img_metas[0][0]['img_shape'][:2], img_metas[0][0]['ori_shape'][:2])
        masks = masks>self.mask_threshold

        if not self.self_regression:
            osm_offsets = osm_offset.repeat(num_prompt,1) # 前面其实可以都不要，但是此刻写代码的我已经忘了各个参数是什么shape了，上面就当是屎山了
            footprints_masks = gt_masks[0].squeeze(0)
            sparse_embeddings, dense_embeddings = self.prompt_encoder(
                points=None,
                boxes=None,
                masks=footprints_masks,
            )
            offsets, _, _, mode = self.mask_decoder.forward_test(
                image_embeddings=x,
                image_pe=self.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_embeddings,
                dense_prompt_embeddings=dense_embeddings,
            )
            offsets = offsets.cpu().numpy()/scale_factor[0]
            mean_1st_channels = masks[:, 0:1, :, :]
            mean_2rd_channels = masks[:, 1:2, :, :]
            mean_last_channels = masks[:, 2:3, :, :]
            masks = masks>self.mask_threshold
            masks = torch.cat([mean_1st_channels, mean_2rd_channels, mean_last_channels], dim=1)
            masks = masks>self.mask_threshold
            # cpu
            masks = masks.cpu()

            # offset = [offset.cpu().numpy()/scale_factor[0]]
            osm_offsets = osm_offsets.cpu().numpy()/scale_factor[0]
            # copy num_prompt times of offset and osm_offset
            # offset = [np.repeat(offset[0],num_prompt,axis=0)]
            # osm_offset = [np.repeat(osm_offset[0],num_prompt,axis=0)]
            masks = np.repeat(masks,num_prompt,axis=0)
            return return_box[0][0]/scale_factor[0], masks, [offsets], [osm_offsets], mode
        else:
            print('Self_regression is not supported in roof only mode!!!!!!!!!!!!!')


def masks_sample_points(masks,k=1):
    """Sample points on mask
    """
    if masks.numel() == 0:
        return torch.zeros((0, 2), device=masks.device)

    h, w = masks.shape[-2:]
    masks = masks.float()
    y = torch.arange(0, h, dtype=torch.float)
    x = torch.arange(0, w, dtype=torch.float)
    y, x = torch.meshgrid(y, x)
    y = y.to(masks)
    x = x.to(masks)

    # k = 10
    samples = []
    for b_i in range(len(masks)):
        select_mask = (masks[b_i]>0)
        x_idx = torch.masked_select(x,select_mask)
        y_idx = torch.masked_select(y,select_mask)

        perm = torch.randperm(x_idx.size(0))
        idx = perm[:k]
        samples_x = x_idx[idx]
        samples_y = y_idx[idx]
        samples_xy = torch.cat((samples_x[:,None],samples_y[:,None]),dim=1)
        samples.append(samples_xy)

    samples = torch.stack(samples)
    return samples

def masks_to_boxes(masks:torch.Tensor):
    """Compute the bounding boxes around the provided masks

    The masks should be in format [N, H, W] where N is the number of masks, (H, W) are the spatial dimensions.

    Returns a [N, 4] tensors, with the boxes in xyxy format
    """
    if masks.numel() == 0:
        return torch.zeros((0, 4), device=masks.device)

    h, w = masks.shape[-2:]
    masks = masks.float()
    y = torch.arange(0, h, dtype=torch.float)
    x = torch.arange(0, w, dtype=torch.float)
    y, x = torch.meshgrid(y, x)
    y = y.to(masks.device)
    x = x.to(masks.device)

    x_mask = ((masks>0) * x.unsqueeze(0))
    x_max = x_mask.flatten(1).max(-1)[0]
    x_min = x_mask.masked_fill(~(masks>0), 1e8).flatten(1).min(-1)[0]

    y_mask = ((masks>0) * y.unsqueeze(0))
    y_max = y_mask.flatten(1).max(-1)[0]
    y_min = y_mask.masked_fill(~(masks>0), 1e8).flatten(1).min(-1)[0]

    return torch.stack([x_min, y_min, x_max, y_max], 1)

def masks_noise(masks):
    masks = masks.float()
    def get_incoherent_mask(input_masks, sfact):
        mask = input_masks.float()
        w = input_masks.shape[-1]
        h = input_masks.shape[-2]
        mask_small = F.interpolate(mask, (h//sfact, w//sfact), mode='bilinear')
        mask_recover = F.interpolate(mask_small, (h, w), mode='bilinear')
        mask_residue = (mask - mask_recover).abs()
        mask_residue = (mask_residue >= 0.01).float()
        return mask_residue
    gt_masks_vector = masks
    mask_noise = torch.randn(gt_masks_vector.shape, device= gt_masks_vector.device) * 1.0
    inc_masks = get_incoherent_mask(gt_masks_vector,  8)
    gt_masks_vector = ((gt_masks_vector + mask_noise * inc_masks) > 0.5).float()
    gt_masks_vector = gt_masks_vector * 255

    return gt_masks_vector
