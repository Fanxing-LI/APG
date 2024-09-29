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
from envs.HoverEnv import HoverEnv2
from utils.launcher import rl_parser, training_params
from utils.type import Uniform
import stable_baselines3 as sb3

args = rl_parser().parse_args()
""" SAVED HYPERPARAMETERS """
training_params["num_env"] = 100
training_params["learning_step"] = 3e7
training_params["comment"] = args.comment
training_params["max_episode_steps"] = 256
training_params["n_steps"] = training_params["max_episode_steps"]
training_params["batch_size"] = training_params["num_env"] * training_params["n_steps"]
training_params["learning_rate"] = 1e-3
save_folder = os.path.dirname(os.path.abspath(sys.argv[0])) + "/saved/"

scene_path = "datasets/spy_datasets/configs/garage_simple_l_medium"
scene_path = "datasets/spy_datasets/configs/garage_empty"

random_kwargs = {
    "state_generator_kwargs": [{
        "position": Uniform(mean=th.tensor([1., 0., 1.5]), half=th.tensor([0.0, 2., 1.]))
    }]
}

dynamics_kwargs = {
    "dt": 0.02,
    "ctrl_dt": 0.02,
    "action_type": "thrust",
}


# torch.autograd.set_detect_anomaly(True)
def main():
    # if train mode, train the model
    if args.train:
        env = HoverEnv2(num_agent_per_scene=training_params["num_env"],
                        random_kwargs=random_kwargs,
                        visual=False,
                        max_episode_steps=training_params["max_episode_steps"],
                        scene_kwargs={
                            "path": scene_path,
                        },
                        dynamics_kwargs=dynamics_kwargs,
                        requires_grad=True,
                        )
        model = TemporalDifferBase(
            policy="MultiInputPolicy",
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
                        }
                    }
                },
                net_arch=dict(
                    pi=[64, 32],
                    qf=[64, 32]),
                activation_fn=torch.nn.ReLU,
                optimizer_kwargs=dict(weight_decay=1e-5),
                share_features_extractor=False,
                deterministic=False,
                squash_output=True,
            ),
            env=env,
            learning_rate=training_params["learning_rate"],
            logger_kwargs=None,
            save_path=save_folder,
            dump_step=1e4,
            horizon=96,
            tau=0.01,
            gamma=0.99,
            lamda=0.99,
            device="cuda",
            seed=training_params["seed"],
            commit=args.comment,
            policy_noise=1.,

        )
        if args.weight is not None:
            model.load(path=save_folder + args.weight)

        start_time = time.time()
        model.learn(training_params["learning_step"])
        model.save()
        training_params["time"] = time.time() - start_time

        savers.save_as_csv(save_folder + "training_params.csv", training_params)

    # Testing mode with a trained weight
    else:
        test_model_path = save_folder + args.weight
        from test import Test
        env = HoverEnv2(num_agent_per_scene=4, visual=True,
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
                             "points": th.tensor([[9., 0, 1], [1, 0, 1]])
                         })


if __name__ == "__main__":
    main()
