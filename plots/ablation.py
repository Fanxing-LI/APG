from common import load_average_data
import os, sys
sys.path.append(os.getcwd())
from VisFly.utils.FigFashion.FigFashion import FigFon
import matplotlib.pyplot as plt


types = ["std", "no_Ent", "no_Value", "no_Ent_Value"]

envs = ["landing", "racing"]

algs = ["MTD"]


FigFon.set_fashion("IEEE")
fig, axeses = FigFon.get_figure_axes(SubFigSize=(1, 2), Column=1,sharey=True, share_legend=True,
                                     Border=(0, 0, 1, 1))

from VisFly.utils.FigFashion.colors import colorsets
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

    if i == 0:
        axeses[0, i].set_ylabel("reward")
        # set legends
        # axeses[0,i].legend()
        FigFon.set_shared_legend(axeses[0, i].lines, algs)

        test = 1

plt.show()
current_file_path = os.path.abspath(__file__)
# Get the directory name of the current file
current_file_dir = os.path.dirname(current_file_path)
fig.savefig(current_file_dir+"/ablation.pdf")

