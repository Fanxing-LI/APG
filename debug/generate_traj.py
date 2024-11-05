import torch as th
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def generate_trajectories(num_traj, current_position, desire_v, dt, max_episodes, next_num):
    """
    Args:
        num_traj: Number of trajectories to generate
        current_position: Tensor of shape (num_traj, 3) representing the starting positions
        desire_v: Desired velocity along the x-axis
        dt: Time step
        max_episodes: Number of steps in each trajectory
        next_num: Additional steps (if any)

    Returns:
        trajectories: Tensor of shape (num_traj, total_len, 3)
    """
    total_len = max_episodes + next_num
    trajectories = th.empty((num_traj, total_len, 3))

    num_functions = 5  # Number of sine and cosine functions to combine

    for i in range(num_traj):
        positions = th.zeros((total_len, 3))
        positions[0] = current_position[i]

        t = th.linspace(0, total_len * dt, total_len)

        # Initialize deviations
        x_deviation = t * desire_v
        y_deviation = th.zeros(total_len)
        z_deviation = th.zeros(total_len)

        for _ in range(num_functions):
            # Random parameters for each sine/cosine function
            freq_y = th.rand(1).item() * 0.1  # Higher frequency range for more flexibility
            phase_y = th.rand(1).item() * 2 * th.pi
            amp_y = th.rand(1).item() * 2.0

            freq_z = th.rand(1).item() * 0.1
            phase_z = th.rand(1).item() * 2 * th.pi
            amp_z = th.rand(1).item() * 2.0

            # Accumulate the deviations
            y_deviation += amp_y * th.sin(2 * th.pi * freq_y * t + phase_y)
            z_deviation += amp_z * th.cos(2 * th.pi * freq_z * t + phase_z)

        positions[:, 0] = current_position[i, 1] + x_deviation
        positions[:, 1] = current_position[i, 1] + y_deviation
        positions[:, 2] = current_position[i, 2] + z_deviation

        trajectories[i] = positions

    return trajectories

# Example usage:
num_traj = 5
current_position = th.tensor([
    [0.0, 0.0, 0.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, 1.0],
    [0.0, 2.0, 0.5],
    [0.0, -2.0, -0.5],
])  # Starting positions for each trajectory

desire_v = 1.0  # Velocity along x-axis
dt = 0.1        # Time step
max_episodes = 100
next_num = 0    # No additional steps

trajectories = generate_trajectories(num_traj, current_position, desire_v, dt, max_episodes, next_num)

# Visualization function remains the same
def visualize_trajectories(trajectories):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    num_traj = trajectories.shape[0]

    for i in range(num_traj):
        traj = trajectories[i]
        ax.plot(traj[:, 0].numpy(), traj[:, 1].numpy(), traj[:, 2].numpy(), label=f'Trajectory {i+1}')

    ax.set_xlabel('X-axis')
    ax.set_ylabel('Y-axis')
    ax.set_zlabel('Z-axis')
    plt.title('Generated Flexible Trajectories')
    plt.legend()
    plt.show()

# Visualize the generated trajectories
visualize_trajectories(trajectories)
