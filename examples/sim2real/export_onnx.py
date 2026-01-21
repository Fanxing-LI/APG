#!/usr/bin/env python3

import torch as th
from typing import Tuple
import sys
import os


sys.path.append(os.path.dirname(os.path.abspath(__file__)) + "/../../")
from VisFly.utils.algorithms.ppo import ppo
from VisFly.utils.type import TensorDict
import yaml
from algorithm.diff_grad_off_policy_algorithm import MTD


task = "racing"

with open(f'/home/lfx-desktop/files/APG/examples/{task}/cfg/ppo.yaml', 'r') as file:
    config = yaml.safe_load(file)

# if train mode, train the model
# from VisFly.envs.HoverEnv import HoverEnv2
# env = HoverEnv2(
#     **config["env"]
# )
# from VisFly.envs.TrackingEnv import TrackEnv2
# env = TrackEnv2(
#     **config["env"]
# )
from VisFly.envs.RacingEnv import RacingEnv2
env = RacingEnv2(
    **config["env"]
)
mtd_version = 8
name = "MTD_deploy_acc_r_4"
mtd = MTD.load(path=f"/home/lfx-desktop/files/APG/examples/{task}/saved/{name}.zip",env=env, device="cuda")
onnxable_model_MTD = mtd.policy
# print(onnxable_model)
# observation = {
#         "depth": th.randn(1, 1, 64, 64),
#         "state": th.randn(1, 16),
#         "vd": th.randn(1,1),
#         "index": th.randn(1,1),
#         "latent": th.randn(1,256),
#         }
# obs = {k: v.cpu().numpy() for k, v in observation.items()}
# observation = {
#     "depth": th.randn(1, 1, 64, 64),
#     "state": th.randn(1, 16),
#     "vd": th.randn(1, 1),
#     "index": th.randn(1, 1),
#     "latent": th.randn(1, 256)
# }
th.manual_seed(42)
# x1 = th.randn((1,1, 64, 64)).cuda()
x2 = th.randn((1,16)).cuda()
# x3 = th.randn((1,1)).cuda()
# x4 = th.randn((1,1)).cuda() 
# x5 = th.randn((1,256)).cuda()
# x = (x1, x2, x3, x4)

# observation_tuple = (
#     observation["depth"],
#     observation["state"],
#     observation["vd"],
#     observation["index"],
#     observation["latent"],
# )
# 构建元组
# observation_tuple = tuple(observation.values())

# onnxable_model.eval()
# onnxable_model_MTD.eval()
# # action = onnxable_model(x1, x2, x3, x4, x5)
# # print(x1.shape, x2.shape, x3.shape, x4.shape, x5.shape)
# th.onnx.export(
#     onnxable_model,
#     # (x1, x2, x3, x4),
#     # args=(x1, x2, x3, x4, x5),
#     args=(x2),
#     f=f"ppo_{task}_{ppo_Version}.onnx",
#     opset_version=17,
#     export_params=True, # store the trained parameter weights inside the model file
#     do_constant_folding=True, # whether to execute constant folding for optimization
#     # input_names = ['depth', 'state', 'vd', 'index'],
#     # input_names = ['state', 'vd', 'index','latent'],
#     input_names = ['state'],
#     # output_names = ['action', 'h', 'depth1', 'state1', 'vd1', 'index1', 'latent1'],
#     # output_names = ['actions', 'values', 'log_prob']
#     # output_names = ['actions', 'values', 'log_prob','h']
#      output_names = ['actions', 'values','h']
#     # verbose=True,
#     # output_names = ['action', 'latent']
# )
th.onnx.export(
    onnxable_model_MTD,
    # (x1, x2, x3, x4),
    # args=(x1, x2, x3, x4, x5),
    args=(x2),
    f=f"{name}.onnx",
    opset_version=17,
    export_params=True, # store the trained parameter weights inside the model file
    do_constant_folding=True, # whether to execute constant folding for optimization
    # input_names = ['depth', 'state', 'vd', 'index'],
    # input_names = ['state', 'vd', 'index','latent'],
    input_names = ['state'],
    # output_names = ['action', 'h', 'depth1', 'state1', 'vd1', 'index1', 'latent1'],
    # output_names = ['actions', 'values', 'log_prob']
    # output_names = ['actions', 'values', 'log_prob','h']
     output_names = ['actions']
    # verbose=True,
    # output_names = ['action', 'latent']
)