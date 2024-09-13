#!/usr/bin/env python3

import sys
import os
import torch as th
import random
import numpy as np
import torch
from utils.common import set_seed

from utils.policies import extractors
from utils.algorithms.differ_grad_algorithm import TemporalDiffer
from utils import savers
from envs.NavigationEnv2 import NavigationEnv2
from utils.launcher import rl_parser, training_params
import stable_baselines3 as sb3

set_seed(42)

args = rl_parser().parse_args()
""" SAVED HYPERPARAMETERS """
training_params["num_env"] = 100
training_params["learning_step"] = 5e6
training_params["comment"] = args.comment
training_params["max_episode_steps"] = 256
training_params["n_steps"] = training_params["max_episode_steps"]
training_params["batch_size"] = training_params["num_env"] * training_params["n_steps"]
training_params["learning_rate"] = 1e-3
save_folder = os.path.dirname(os.path.abspath(sys.argv[0])) + "/saved/"

scene_path = "datasets/spy_datasets/configs/garage_simple_l_medium"
scene_path = "datasets/spy_datasets/configs/garage_empty"
# scene_path = "datasets/spy_datasets/configs/garage_simple_l"
if "medium" in scene_path:
    target = th.as_tensor([13, 0, 1.])
elif "long" in scene_path:
    target = th.as_tensor([18, 0, 1.])
else:
    target = th.as_tensor([9, 0, 1.])


random_kwargs = {
    "state_generator":
        {
            "class": "Uniform",
            "kwargs":[
                {"position": {"mean": [1., 0., 1.5], "half": [0.0, 2., 1.]}},
            ]
        }
}
# random_kwargs = {
#     "state_generator":
#         {
#             "class": "Uniform",
#             "kwargs":[
#                 {"position": {"mean": [1., 0., 1.5], "half": [0.0, 0.0, .0]}},
#             ]
#         }
# }


dynamics_kwargs = {
    "dt": 0.02,
    "ctrl_dt": 0.02,
    "action_type": "thrust",
}


# torch.autograd.set_detect_anomaly(True)


def main():
    # if train mode, train the model
    if args.train:
        env = NavigationEnv2(num_agent_per_scene=training_params["num_env"],
                             random_kwargs=random_kwargs,
                             visual=True,
                             max_episode_steps=training_params["max_episode_steps"],
                             scene_kwargs={
                                 "path": scene_path,
                             },
                             dynamics_kwargs=dynamics_kwargs,
                             requires_grad=True,
                             target=target
                             )
        model = TemporalDiffer(
            policy="MultiInputPolicy",
            policy_kwargs=dict(
                features_extractor_class=extractors.StateImageExtractor,
                features_extractor_kwargs={
                    "net_arch": {
                        "depth": {
                            "mlp_layer": [64,16,4],
                            "channels": [],
                            # "bn": False,
                            "ln":False,
                            # "channels": [3, 6],
                            # "kernel_size":[3,3],
                        },
                        "state": {
                            # "mlp_layer": [128, 64],
                            "mlp_layer": [32],
                            "bn":False,
                        },
                        # "target": {
                        #     "mlp_layer": [128, 64],
                        # }ff
                    }
                },
                pi_features_extractor_class=None,
                pi_features_extractor_kwargs={},
                vf_features_extractor_class=None,
                vf_features_extractor_kwargs={},
                net_arch=dict(
                    pi=[32,32],
                    qf=[32,16]),
                activation_fn=torch.nn.ReLU,
                optimizer_class=th.optim.AdamW,
                optimizer_kwargs=dict(weight_decay=1e-5),
                share_features_extractor=False,
                deterministic=False,
                squash_output=True,
            ),
            env=env,
            learning_rate=training_params["learning_rate"],
            logger_kwargs=None,
            save_path=save_folder,
            dump_step=5e4,
            horizon=48,
            tau=0.1,
            gamma=0.99,
            lamda=.99,
            device="cuda",
            seed=training_params["seed"],
            commit=args.comment,
            policy_noise=1,
            n_steps=10,
            buffer_size=1e6,
            batch_size=2e5,
            clip_range_vf=0.1,
        )
        if args.weight is not None:
            model.load(path=save_folder + args.weight)

        model.learn(training_params["learning_step"])
        model.save()

        savers.save_as_csv(save_folder + "training_params.csv", training_params)

    # Testing mode with a trained weight
    else:
        test_model_path = save_folder + args.weight
        from test import Test
        env = NavigationEnv2(num_agent_per_scene=4, visual=True,
                             random_kwargs=random_kwargs,
                             scene_kwargs={
                                 "path": scene_path,
                                 "render_settings": {
                                     "mode": "fix",
                                     "view": "custom",
                                     "resolution": [1080, 1920],
                                     # "position": th.tensor([[6., 6.8, 5.5], [6,4.8,4.5]]),
                                     "position": th.tensor([[7., 6.8, 5.5], [7, 4.8, 4.5]]),

                                     # "point": th.tensor([[9., 0, 1], [1, 0, 1]]),
                                     "trajectory": True,
                                 },

                             },
                             dynamics_kwargs=dynamics_kwargs,
                             requires_grad=True
                             )
        model = TemporalDiffer(
            env=env,
            policy=sb3.td3.policies.MultiInputPolicy,
        )

        model.load(test_model_path)

        test_handle = Test(
            model=model,
            save_path=os.path.dirname(os.path.realpath(__file__)) + "/saved/test",
            name=args.weight)
        test_handle.test(is_fig=True, is_fig_save=True, is_render=True, is_video=True, is_video_save=True,
                         render_kwargs={
                             "points": th.tensor([[9., 0, 1], [1, 0, 1]])
                         })


if __name__ == "__main__":
    main()
