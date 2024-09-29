#!/usr/bin/env python3

import sys
import os
import numpy as np
import torch
import time

sys.path.append(os.getcwd())
from utils.policies import extractors
from utils.algorithms.ppo import ppo
from utils import savers
import torch as th
from envs.NavigationEnv import NavigationEnv
from utils.launcher import rl_parser, training_params
from utils.type import Uniform
from envs.NavigationEnv2 import NavigationEnv2


args = rl_parser().parse_args()
""" SAVED HYPERPARAMETERS """
training_params["num_env"] = 100
training_params["learning_step"] = 1e7
training_params["comment"] = args.comment
training_params["max_episode_steps"] = 256
training_params["n_steps"] = training_params["max_episode_steps"]
training_params["batch_size"] = training_params["num_env"] * training_params["n_steps"]
training_params["learning_rate"] = 1e-3
save_folder = os.path.dirname(os.path.abspath(sys.argv[0])) + "/saved/"

scene_path = "datasets/spy_datasets/configs/garage_simple_l_medium"

random_kwargs = {
    "state_generator_kwargs": [{
        "position": Uniform(mean=th.tensor([1., 0., 1.5]), half=th.tensor([0.0, 2., 1.]))
    }]
}

torch.autograd.detect_anomaly()
# random_kwargs = {}
latent_dim = None

def main():
    # if train mode, train the model
    if args.train:
        env = NavigationEnv2(num_agent_per_scene=training_params["num_env"],
                             state_random_kwargs=random_kwargs,
                             visual=True,
                             max_episode_steps=training_params["max_episode_steps"],
                             scene_kwargs={
                                 "path": scene_path,
                             },
                             dynamics_kwargs={
                                 "dt": 0.02,
                                 "ctrl_dt": 0.02,
                                 # "action_type":"velocity",
                             },
                             requires_grad=False,
                             )
        if args.weight is not None:
            model = ppo.load(save_folder + args.weight, env=env)
        else:
            model = ppo(
                policy="CustomMultiInputPolicy",
                policy_kwargs=dict(
                    features_extractor_class=extractors.StateTargetExtractor,
                    features_extractor_kwargs={
                        "net_arch": {
                            # "depth": {
                            #     "mlp_layer": [128, 64],
                            #     "channels": [],
                            # },
                            "state": {
                                "mlp_layer": [128, 64],
                            },
                            "target": {
                                "mlp_layer": [128, 64],
                            },
                        }
                    },
                    net_arch=dict(
                        pi=[64, 32],
                        vf=[64, 32]),
                    activation_fn=torch.nn.ReLU,
                    optimizer_kwargs=dict(weight_decay=1e-5),
                ),
                env=env,
                verbose=training_params["verbose"],
                tensorboard_log=save_folder,
                gamma=training_params["gamma"],  # lower 0.9 ~ 0.99
                n_steps=training_params["n_steps"],
                ent_coef=training_params["ent_coef"],
                learning_rate=training_params["learning_rate"],
                vf_coef=training_params["vf_coef"],
                max_grad_norm=training_params["max_grad_norm"],
                batch_size=training_params["batch_size"],
                gae_lambda=training_params["gae_lambda"],
                n_epochs=training_params["n_epochs"],
                clip_range=training_params["clip_range"],
                device="cuda",
                seed=training_params["seed"],
                comment=args.comment,
            )

        start_time = time.time()
        model.learn(training_params["learning_step"])
        model.save()
        training_params["time"] = time.time() - start_time

        savers.save_as_csv(save_folder + "training_params.csv", training_params)

    # Testing mode with a trained weight
    else:
        test_model_path = save_folder + args.weight
        from test import Test
        env = NavigationEnv2(num_agent_per_scene=1, visual=True,
                             state_random_kwargs=random_kwargs,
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
                                 }
                             },
                             latent_dim=latent_dim)
        model = ppo.load(test_model_path, env=env)

        test_handle = Test(
                           model=model,
                           save_path=os.path.dirname(os.path.realpath(__file__)) + "/saved/test",
                           name=args.weight)
        test_handle.test(is_fig=True, is_fig_save=True, is_render=True, is_video=True, is_video_save=True,
        render_kwargs ={
            "points": th.tensor([[13., 0, 1], [1, 0, 1]])
        })


if __name__ == "__main__":
    main()
