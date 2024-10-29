from copy import deepcopy

from torchviz import make_dot
import torch as th

H = 5


def d(x, a):
    x = (x + a) * 2
    return x


class Net(th.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = th.nn.Linear(10, 10)

    def forward(self, x):
        return self.fc(x)


n = 100
x = th.zeros((n, 10))

loss = 0
policy = Net()
for i in range(H):
    x = d(x, policy(x))
    loss += (x * th.rand((10,))).sum()
graph = make_dot(loss, params=dict(policy.named_parameters()))
graph.render("computational_graph_H5_Inplace", format="png")

x2 = th.zeros((n, 10))

loss2 = 0
policy2 = deepcopy(Net())
for i in range(H):
    x2 = d(x2, policy(x2))
    # loss2 += (x2 * th.rand((10,))).sum()
    loss2 = loss2 + (x2 * th.rand((10,))).sum()
graph = make_dot(loss2, params=dict(policy2.named_parameters()))
graph.render("computational_graph_H5_NoInplace", format="png")
