# Attribution and changes

This educational adaptation is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [LICENSE](LICENSE). Retain this notice and attribution with copies.

- Qi Xun Yeo, Yanyan Li and Gim Hee Lee, [Statistical Confidence Rescoring for Robust 3D Scene Graph Generation from Multi-View Images](https://arxiv.org/abs/2508.06546), ICCV 2025. [Original implementation, pinned revision](https://github.com/qixun1/scrssg/tree/6e4c7ecd00af79b98023f83895b5bf52ea4a0db1), derived from [Shun-Cheng Wu et al.](https://github.com/ShunChengWu/3DSSG). See also [SceneGraphFusion](https://arxiv.org/abs/2103.14898) and [JointSSG](https://arxiv.org/abs/2305.02743).
- Adapted modules in model.py and data.py correspond to ssg/scrssg.py, ssg/models/network_GNN.py (MSG_FAN, JointGNN), edge_encoder.py (EdgeDescriptor_plane), encoder/point_encoders.py, classifier/point_classifier.py and ssg/utils/util_data.py. The inference port uses native PyTorch aggregation, RSN updates, guarded yaw boxes, masked DINO features and eight independent sigmoid outputs. It omits confidence rescoring and loads the MVSG checkpoint.
- [DINOv2](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) by Meta is loaded separately. Its code and weights are not redistributed.
- Johanna Wald et al., [3RScan](https://github.com/WaldJohannaU/3RScan) and [3DSSG](https://3dssg.github.io/). The datasets remain subject to their own terms.

The MVSG integration adapts Dina's model.py and data.py in src/models/mvsg.py and src/graph. The RGB adapter adds ordered frames, track masks and estimated metric alignment. Deployment uses the selected E1 weights and their RGB thresholds.
