from VisFly.utils.FigFashion.FigFashion import FigFon
import torch as th
import matplotlib.pyplot as plt
from VisFly.utils.FigFashion.colors import colorsets
from common import load_average_data

FigFon.set_fashion("IEEE")

fig, axeses = FigFon.get_figure_axes(SubFigSize=(1, 2), Column=1, share_legend=True, HeightScale=1.1)

x = th.arange(0,1,0.02)
f1 = lambda x: 20*(x<0.1)
f2 = lambda x:5*(-th.log(x+0.01))
f3 = lambda x:(1/(x+0.05))


# legend

colors = colorsets["Modern Scientific"]

envs = ["hovering", "landing"]

types_alias = {
    "h16": "H=16",
    "h32": "H=32",
    "h64": "H=64",
    "std": "H=96",
    "h128": "H=128",
}


alg = "MTD"
for i, env in enumerate(envs):
    root_path = f"examples/{env}/saved/"
    for j, tp in enumerate(list(types_alias.keys())):
        path = f"{root_path}/{alg}"
        data = load_average_data(path, tag=tp)
        r = data["rollout/ep_rew_mean"]
        s = data["rollout/success_rate"]
        alpha=0.2
        axeses[i].plot(r.step, r.mean(), color=colors[j], label=types_alias[tp])
        axeses[i].fill_between(r.step, r.min(), r.max(), color=colors[j], alpha=alpha)
        axeses[i].set_xlabel("Time-steps")
        axeses[i].set_title(env.capitalize())
        # axeses[1].plot(r.t, r.mean(), color=colors[j], label=types_alias[tp])
        # axeses[1].fill_between(r.t, r.min(), r.max(), color=colors[j], alpha=alpha)
        # axeses[1].set_xlabel("Wall-time (s)")

# axeses[1].set_xlim(0,100)
# axeses[0].set_xlim(0,1e6)
# axeses[1].set_xlim(0, 6e6)
# axeses[1].set_ylim(0, 400)
# axeses[2].set_xlim(0, 6e6)
# axeses[0].legend()
handles, labels = axeses[1].get_legend_handles_labels()

FigFon.set_shared_legend(handles, list(types_alias.values()), Cols=5)

plt.show()

fig.savefig("plots/h_analysis.png",dpi=300)