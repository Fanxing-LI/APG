# load tensorboard data and plot

import os, sys
from typing import Dict
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

sys.path.append(os.getcwd())
from tensorboard.backend.event_processing import event_accumulator
import torch as th
import numpy as np
from VisFly.utils.FigFashion.FigFashion import FigFon
from dataclasses import dataclass

FigFon.set_fashion("IEEE")
fig, axeses = FigFon.get_figure_axes(SubFigSize=(2, 4), sharey=True, share_legend=True,
                                     Border=(0, 0, 1, 1))

algs = [
    "MTD",
    "PPO",
    "SHAC",
    "BPTT"
]
envs = [
    "hover",
    # "tracking",
    # "landing",
    # "racing"
]


@dataclass
class log:
    t: np.ndarray
    v: np.ndarray
    step: np.ndarray
    is_interpolated: bool = False

    def __mul__(self, other):
        return log(self.t, self.v * other, self.step)

    def __add__(self, other):
        return log(self.t, self.v + other, self.step)

    def __truediv__(self, other):
        return log(self.t, self.v / other, self.step)

    def interpolate(self):
        new_step = np.arange(self.step[0], round(self.step[-1], -5), 10000)
        self.v = np.interp(new_step, self.step, self.v)
        self.t = np.interp(new_step, self.step, self.t)
        self.step = new_step
        self.is_interpolated = True

        return self

    def append(self, other):
        assert self.is_interpolated

        # self.t = np.stack([self.t, other.t])
        self.v = np.vstack([np.atleast_2d(self.v), np.atleast_2d(other.v)])
        # self.step = np.stack([self.step, other.step])

        return self

    def max(self):
        return np.max(self.v, 0)

    def min(self):
        return np.min(self.v, 0)

    def mean(self):
        return np.mean(self.v, 0)


def load_tensorboard_log(path):
    # child file in this path folder
    path = os.path.join(path, os.listdir(path)[0])
    ea = event_accumulator.EventAccumulator(path)
    ea.Reload()
    tags = ea.Tags()['scalars']
    tag = tags[0]  # Replace with the tag you are interested in
    events = ea.Scalars(tag)
    # Get the list of tags
    tags = ea.Tags()['scalars']
    events = ea.Scalars(tag)

    # convert log file data which tag includes "rollout/" to self defined class log
    data = {}
    for tag in tags:
        if "rollout/" in tag:
            events = ea.Scalars(tag)
            t = np.array([e.wall_time for e in events])
            t = t - t[0]
            v = np.array([e.value for e in events])
            v = gaussian_filter1d(v, sigma=2)
            step = np.array([e.step for e in events])
            data[tag] = log(t, v, step).interpolate()

    return data


def load_average_data(root_path, tag="std"):
    i = 5
    all_data = []
    for i in range(i):
        path = root_path + f"_{tag}_{i + 1}"
        data = load_tensorboard_log(path)
        all_data.append(data)

    sum_data: Dict = all_data[0]
    for key in sum_data.keys():
        for i in range(1, len(all_data)):
            sum_data[key].append(all_data[i][key])
    return sum_data


from colors import colorsets

colors = colorsets["Modern Scientific"]

for i, env in enumerate(envs):
    root_path = f"examples/{env}/saved/"
    for j, alg in enumerate(algs):
        path = f"{root_path}/{alg}"
        data = load_average_data(path)
        r = data["rollout/ep_rew_mean"]
        s = data["rollout/success_rate"]
        alpha=0.2
        axeses[0, i].plot(r.step, r.mean(), color=colors[j], label=alg)
        axeses[0, i].fill_between(r.step, r.min(), r.max(), color=colors[j], alpha=alpha)
        axeses[0, i].set_xlabel("time steps")

        axeses[1, i].plot(r.t, r.mean(), color=colors[j], label=alg)
        axeses[1, i].fill_between(r.t, r.min(), r.max(), color=colors[j], alpha=alpha)
        axeses[1, i].set_xlabel("wall-time (s)")

    if i == 0:
        axeses[0, i].set_ylabel("reward")
        axeses[1, i].set_ylabel("reward")
        # set legends
        # axeses[0,i].legend()
        FigFon.set_shared_legend(axeses[0, i].lines, algs)

        test = 1

plt.show()
current_file_path = os.path.abspath(__file__)
# Get the directory name of the current file
current_file_dir = os.path.dirname(current_file_path)
fig.savefig(current_file_dir+"/std_compa.pdf")
