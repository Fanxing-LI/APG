#!/usr/bin/env python3

import sys
import os
import torch
import time

sys.path.append(os.getcwd())
from utils.policies import extractors
from utils.algorithms.differ_grad_algorithm import TemporalDifferBase
from utils import savers
import torch as th
from envs.NavigationEnv2 import NavigationEnv2
from utils.launcher import rl_parser, training_params
from utils.type import Uniform
import stable_baselines3 as sb3
from stable_baselines3.td3 import TD3

args = rl_parser().parse_args()
""" SAVED HYPERPARAMETERS """
training_params["num_env"] = 100
training_params["learning_step"] = 0.5e7
training_params["comment"] = args.comment
training_params["max_episode_steps"] = 256
training_params["n_steps"] = training_params["max_episode_steps"]
training_params["batch_size"] = training_params["num_env"] * training_params["n_steps"]
training_params["learning_rate"] = 1e-3
save_folder = os.path.dirname(os.path.abspath(sys.argv[0])) + "/saved/"

scene_path = "datasets/spy_datasets/configs/garage_simple_l_medium"
scene_path = "datasets/spy_datasets/configs/garage_empty"

random_kwargs = {
    "state_generator":
        {
            "class": "Uniform",
            "kwargs":[
                {"position": {"mean": [1., 0., 1.5], "half": [0.0, 2., 1.]}},
            ]
        }
}

# random_kwargs = {}

#
# latent_dim = 256
# latent_dim = None
# torch.autograd.set_detect_anomaly(True)


def main():
    # if train mode, train the model
    if args.train:
        env = NavigationEnv2(num_agent_per_scene=training_params["num_env"],
                             random_kwargs=random_kwargs,
                             visual=False,
                             max_episode_steps=training_params["max_episode_steps"],
                             scene_kwargs={
                                 "path": scene_path,
                             },
                             dynamics_kwargs={
                                 "dt": 0.02,
                                 "ctrl_dt": 0.02,
                                 # "action_type":"velocity",
                             },
                             # requires_grad=True,
                             )
        model = TD3(
            policy="MultiInputPolicy",
            policy_kwargs=dict(
                features_extractor_class=extractors.StateExtractor,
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
                            "mlp_layer": [100],
                            "bn":False,
                        },
                        # "target": {
                        #     "mlp_layer": [128, 64],
                        # }ff
                    }
                },
                net_arch=dict(
                    pi=[200,200],
                    qf=[200,200]),
                activation_fn=torch.nn.ELU,
                # optimizer_kwargs=dict(weight_decay=1e-4),
                share_features_extractor=False,

                # deterministic=False,

            ),
            env=env,
            learning_starts=1e6,
            learning_rate=training_params["learning_rate"],
            # batch_size=training_params["batch_size"],
            # logger_kwargs=None,
            # save_path=save_folder,
            # dump_step=1e4,
            # horizon=96,
            # tau=0.01,
            # gamma=0.95,
            # # lamda=0.99,
            batch_size=100000,
            # device="cuda",
            seed=training_params["seed"],
            # commit=args.comment,
            # policy_noise=0.,
            train_freq=(256, "step"),
            verbose=1,
            tensorboard_log=save_folder,
            gradient_steps=10

        )
        if args.weight is not None:
            model.load(path=save_folder + args.weight)

        start_time = time.time()
        model.learn(training_params["learning_step"], log_interval=100,
                    reset_num_timesteps=False,
                    # progress_bar=True
                    )
        # model.save()
        training_params["time"] = time.time() - start_time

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
                             requires_grad=False
                             )
        model = TemporalDifferBase(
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
                             # "points": th.tensor([[13., 0, 1], [1, 0, 1]])
                         })


if __name__ == "__main__":
    main()
