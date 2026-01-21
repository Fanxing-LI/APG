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
f4 = lambda x:(0.4/(x+0.02))


# legend


axeses[0].set_xlabel("x")
axeses[0].set_ylabel("y")

axeses[0].set_title("Relaxation Functions")

colors = colorsets["Modern Scientific"]

envs = ["racing"]

types_alias = {
    "std": "Standard",
    "relax_log": "Logarithm",
    "relax_inv": "Exponent",
    # "relax_inv2": "Exponent2",
}
axeses[0].plot(x, f1(x), label="ABPT with Binary Reward")
axeses[0].plot(x, f2(x), label="Logarithm")
axeses[0].plot(x, f3(x), label="Exponent")
# axeses[1].plot(x, f4(x), label="Exponent2")

alg = "MTD"
labels = ["ABPT with Binary Reward", "Logarithm", "Exponent",
          # "Exponent2"
          ]
for i, env in enumerate(envs):
    root_path = f"examples/{env}/saved/"
    for j, tp in enumerate(list(types_alias.keys())):
        path = f"{root_path}/{alg}"
        data = load_average_data(path, tag=tp)
        r = data["rollout/ep_rew_mean"]
        s = data["rollout/success_rate"]
        num_gate = data["rollout/ep_past_gate_mean"]
        alpha=0.2
        # axeses[1].plot(r.step, r.mean(), color=colors[j], label=tp)
        # axeses[1].fill_between(r.step, r.min(), r.max(), color=colors[j], alpha=alpha)
        # axeses[1].set_xlabel("Time-steps")
        axeses[1].plot(num_gate.step, num_gate.mean(), color=colors[j], label=labels[j])
        axeses[1].fill_between(num_gate.step, num_gate.min(), num_gate.max(), color=colors[j], alpha=alpha)
        axeses[1].set_xlabel("Time-steps")
axeses[1].set_xlim(0, 6e6)
# axeses[2].set_ylim(0, 400)
# axeses[1].set_xlim(0, 6e6)
# axeses[1].set_title("Reward")
axeses[1].set_title("Number of Past Gates")

# Get the handles and labels from axes[2]
handles, labels = axeses[1].get_legend_handles_labels()

FigFon.set_shared_legend(handles, labels)
# Place the legend in the empty subplot (axes[3])
# axeses[2].legend(handles, labels, loc='center left', frameon=False)
# axeses[3].axis('off')  # Hide the axes frame
# axeses[0].axis('off')  # Hide the axes frame
# axeses[2].set_ylim(0, 400)
plt.show()
fig.savefig("plots/relaxation_functions.png", dpi=300)