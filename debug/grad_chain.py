import torch as th


def d(x, b):
    return x * 2 + b


class net(th.nn.Module):

    def __init__(
            self,
            input,
            output):
        super().__init__()
        self.net = th.nn.Linear(input, output)

    def forward(self, x):
        return self.net(x)


n = net(3, 1)
opti = th.optim.Adam(n.parameters(), lr=0.01)
step = 100
x = th.rand((100, 3))
for i in range(step):
    a = n(x)
    x = d(x,a)
    if i == 30:
        x[5,:] = 0

l = th.empty((100, 3)) - x
l = l.mean()

opti.zero_grad()
l.backward()
opti.step()
