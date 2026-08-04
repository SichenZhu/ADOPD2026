# Third-Party Software and Model Notices

The Apache License 2.0 in [`LICENSE`](LICENSE) applies to original ADOPD2026
source code in this repository. It does not replace or supersede the licenses,
acceptable-use policies, or other terms attached to third-party software,
model architectures, pretrained weights, or fine-tuned checkpoints.

## Model Zoo Dependencies

The model adapters rely on the following upstream projects. The pinned source
revision for each adapter is recorded in its `upstream.json` file.

| Component | Upstream source | Local integration |
| --- | --- | --- |
| Eagle / LocateAnything | [NVlabs/Eagle](https://github.com/NVlabs/Eagle) | `model_zoo/locateanything_3b/` and `model_zoo/locateanything_3b_tagger/` |
| RF-DETR | [roboflow/rf-detr](https://github.com/roboflow/rf-detr) | `model_zoo/rf_detr/` |
| YOLOv12 | [sunsmarterjie/yolov12](https://github.com/sunsmarterjie/yolov12) | `model_zoo/yolov12/` |
| SAM3 / SAM3.1 | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) | `model_zoo/sam3/` and `model_zoo/sam3_1/` |

Files under `model_zoo/locateanything_3b/overlays/` and
`model_zoo/locateanything_3b_tagger/overlays/` are compatibility overlays for
the pinned Eagle source. They retain their existing upstream copyright notices
where present and must be used under the applicable upstream terms.

## Released Checkpoints

The nine ADOPD checkpoints are distributed separately from this source tree:

- [LocateAnything-3B-text-box-ADOPD](https://huggingface.co/adopd/LocateAnything-3B-text-box-ADOPD)
- [LocateAnything-3B-polygon-ADOPD](https://huggingface.co/adopd/LocateAnything-3B-polygon-ADOPD)
- [LocateAnything-3B-dual-image-tagger-ADOPD](https://huggingface.co/adopd/LocateAnything-3B-dual-image-tagger-ADOPD)
- [RF-DETR-Large-detection-ADOPD](https://huggingface.co/adopd/RF-DETR-Large-detection-ADOPD)
- [RF-DETR-Seg-2XL-segmentation-ADOPD](https://huggingface.co/adopd/RF-DETR-Seg-2XL-segmentation-ADOPD)
- [YOLOv12-X-detection-ADOPD](https://huggingface.co/adopd/YOLOv12-X-detection-ADOPD)
- [YOLOv12-Seg-X-segmentation-ADOPD](https://huggingface.co/adopd/YOLOv12-Seg-X-segmentation-ADOPD)
- [SAM3-segmentation-ADOPD](https://huggingface.co/adopd/SAM3-segmentation-ADOPD)
- [SAM3.1-segmentation-ADOPD](https://huggingface.co/adopd/SAM3.1-segmentation-ADOPD)

Each checkpoint repository provides its own model card and governing terms.
The Apache License 2.0 for this repository does not grant rights to checkpoint
weights or to any underlying pretrained model.

## Dataset

The [ADOPD2026 dataset](https://huggingface.co/datasets/adopd/adopd2026) is a
separate work with its own dataset card and license. It is not licensed by this
repository's Apache License 2.0.
