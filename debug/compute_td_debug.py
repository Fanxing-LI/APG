from algorithm.common import compute_td_returns
import torch as th


def plot_debug(r, done, next_value, episode_done, returns):
    import matplotlib.pyplot as plt
    r = th.stack(r)
    done = th.stack(done)
    next_value = th.stack(next_value)
    episode_done = th.stack(episode_done)
    returns = th.stack(returns)
    def plot(index, fig_name):
        fig = plt.figure(fig_name, figsize=(10, 6))
        axeses = fig.subplots(3, 1)
        # left axis plot r, right axis plot returns
        axeses[0].plot(r[:, index].cpu().numpy(), label='r')
        axeses[0].set_ylabel('r')
        axeses[0].set_title(fig_name)
        ax2 = axeses[0].twinx()
        ax2.set_ylabel('returns')
        ax2.plot(returns[:, index].cpu().numpy(), label='returns', color='r')

        axeses[1].plot(done[:, index].cpu().numpy(), label='done')
        axeses[1].set_ylabel('done')
        axeses[2].plot(episode_done[:, index].cpu().numpy(), label='episode_done')
        axeses[2].set_ylabel('episode_done')


        plt.show()

    # which to plot
    episode_done_index = th.where(episode_done)
    done_index = th.where(done)
    done_but_episiode_not_done = th.where(done & ~episode_done)
    if episode_done.any():
        plot(episode_done_index[1][0], 'episode_done')
    if done.any():
        print(done_index)
        plot(done_index[1][0], 'done')
    if (done & ~episode_done).any():
        plot(done_but_episiode_not_done[1][0], 'done_but_episiode_not_done')

l = 100
batch_size = 1
gamma = 0.99

r = [th.tensor((1,)) for _ in range(l)]
next_value = [th.tensor((5,)) for _ in range(l)]
done = [th.zeros((1,), dtype=th.bool) for _ in range(l)]
episode_done = [th.zeros((1,), dtype=th.bool) for _ in range(l)]


done[20][0] = True
returns = compute_td_returns(r=r, next_value=next_value, done=done, episode_done=episode_done, gamma=gamma)
plot_debug(r, done, next_value, episode_done, returns)
test =1
