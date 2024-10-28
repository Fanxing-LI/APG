import torch as th
import time

n = 100
pos = [th.empty((1, 3)) for _ in range(n)]
ori = [th.empty((1, 4)) for _ in range(n)]
vel = [th.empty((1, 3)) for _ in range(n)]
vel2 = [th.empty((1, 3)) for _ in range(n)]

start_time = time.time()
steps = 1000
for _ in range(steps):
    a = th.cat(pos)
    b = th.cat(ori)
    c = th.cat(vel)
    d = th.cat(vel2)
    for j in range(n):
        pos[j] = pos[j] * 1.000001
        ori[j] = ori[j] * 1.000001
        vel[j] = vel[j] * 1.000001
        vel2[j] = vel2[j] * 1.000001

end_time = time.time()

# print debug FPS
print(f"cat FPS {n * steps / (end_time - start_time)}")

from VisFly.envs.base.droneEnv import DroneEnvsBase

env = DroneEnvsBase(num_scene=1, num_agent_per_scene=n, visual=False,
                    dynamics_kwargs={
                        # "ctrl_delay":False
                    })

env.reset()
a = th.rand((n, 4))
start_time = time.time()
for _ in range(steps):
    env.step(a)
end_time = time.time()

print(f"ENV FPS{n * steps / (end_time - start_time)}")
print(1 / (1 / 133780 + 1 / 50000))
test = 1
