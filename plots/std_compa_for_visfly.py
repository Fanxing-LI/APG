# load tensorboard data and plot
from common import load_average_data
import os, sys
from typing import Dict
import matplotlib.pyplot as plt

sys.path.append(os.getcwd())

from VisFly.utils.FigFashion.FigFashion import FigFon

FigFon.set_fashion("IEEE")
fig, axeses = FigFon.get_figure_axes(SubFigSize=(1, 2),share_legend=True, Column=1,
                                     Border=(0, 0, 1, 1))

algs = [
    # "MTD",
    "PPO",
    # "SHAC",
    "BPTT"
]
algs_alias = [
    # "ABPT",
    "PPO",
    # "SHAC",
    "BPTT"
]
envs = [
    "hovering",
    "tracking",
    # "landing",
    # "racing"
]

envs_n =[
    "悬停",
    "跟踪",
]

from VisFly.utils.FigFashion.colors import colorsets

colors = colorsets["Modern Scientific"]
plt.rcParams['axes.prop_cycle'] = plt.cycler('color', colors)


for i, env in enumerate(envs):
    root_path = f"examples/{env}/saved/"
    for j, alg in enumerate(algs):
        path = f"{root_path}/{alg}"
        data = load_average_data(path)
        r = data["rollout/ep_rew_mean"]
        s = data["rollout/success_rate"]
        alpha=0.2
        axeses[i].plot(r.step, r.mean(), color=colors[j], label=alg)
        axeses[i].fill_between(r.step, r.min(), r.max(), color=colors[j], alpha=alpha)
        axeses[i].set_xlabel("步数")
        axeses[i].set_xlim([0, 3e6])

        # axeses[1, i].plot(r.t, r.mean(), color=colors[j], label=alg)
        # axeses[1, i].fill_between(r.t, r.min(), r.max(), color=colors[j], alpha=alpha)
        # axeses[1, i].set_xlabel("Wall-time (s)")

        axeses[i].set_title(envs_n[i])
    if i == 0:
        axeses[i].set_ylabel("奖励")
        # axeses[1, i].set_ylabel("Reward")
        # set legends
        # axeses[0,i].legend()
        FigFon.set_shared_legend(axeses[ i].lines, algs_alias)

        test = 1

plt.show()
current_file_path = os.path.abspath(__file__)
# Get the directory name of the current file
current_file_dir = os.path.dirname(current_file_path)
fig.savefig(current_file_dir+"/std_compa_visfly_cn.png")
