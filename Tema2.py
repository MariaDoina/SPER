import numpy as np
import matplotlib.pyplot as plt

# ===================== (a) Potential Field Calculation =====================
a1, a2 = 1.0, 0.1
obstacles = np.array([[2, 2], [4, 4], [3, 1]])  # Obstacle centers
goal = np.array([5, 5])  # Goal point

# Create meshgrid for visualization
x = np.linspace(0, 6, 100)
y = np.linspace(0, 6, 100)
X, Y = np.meshgrid(x, y)
P_total = np.zeros_like(X)

# Compute total potential field
for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        p = np.array([X[i, j], Y[i, j]])
        attr = np.linalg.norm(p - goal)
        repulse = sum([a1 / (a2 + np.linalg.norm(p - c)) for c in obstacles])
        P_total[i, j] = attr + repulse

# Gradient of the potential field
def grad_potential(p, goal, obstacles, a1=1.0, a2=0.1):
    grad_attr = (p - goal) / np.linalg.norm(p - goal)
    grad_repulse = sum([
        (-a1 / (a2 + np.linalg.norm(p - c))**2) * ((p - c) / np.linalg.norm(p - c))
        for c in obstacles
    ])
    return grad_attr + grad_repulse

# ===================== (b) Single Agent Trajectory =====================
T_single = 0.1
steps_single = 200
trajectory = [np.array([0.5, 0.5])]  # Initial point

for _ in range(steps_single):
    p = trajectory[-1]
    grad = grad_potential(p, goal, obstacles)
    u = -grad
    p_next = p + T_single * u
    trajectory.append(p_next)
trajectory = np.array(trajectory)

# ===================== (c) Multi-Agent Formation =====================
num_agents = 3
d_desired = 0.5
zeta = 1.5
T_multi = 0.05
steps_multi = 300

np.random.seed(0)
positions = np.random.rand(num_agents, 2) * 2
trajectories = [ [pos.copy()] for pos in positions ]

def compute_collision_avoidance(i, positions, d_desired, zeta):
    p_i = positions[i]
    total = np.zeros(2)
    for j, p_j in enumerate(positions):
        if i == j:
            continue
        dist = np.linalg.norm(p_i - p_j)
        if dist == 0:
            continue
        total += zeta * (dist - d_desired) * ((p_i - p_j) / dist)
    return total

for _ in range(steps_multi):
    new_positions = []
    for i in range(num_agents):
        p_i = positions[i]
        grad = grad_potential(p_i, goal, obstacles)
        avoid = compute_collision_avoidance(i, positions, d_desired, zeta)
        u_i = -grad - avoid
        p_next = p_i + T_multi * u_i
        new_positions.append(p_next)
        trajectories[i].append(p_next)
    positions = new_positions

# ===================== Plot All in One Figure =====================
fig, ax = plt.subplots(figsize=(10, 8))

from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm

# ===================== (d) 3D Plot of Potential Field =====================
fig_3d = plt.figure(figsize=(12, 8))
ax_3d = fig_3d.add_subplot(111, projection='3d')

surf = ax_3d.plot_surface(X, Y, P_total, cmap=cm.coolwarm, linewidth=0, antialiased=False)
fig_3d.colorbar(surf, ax=ax_3d, shrink=0.5, aspect=10, label="Potential")

ax_3d.set_title("3D Potential Field")
ax_3d.set_xlabel("X")
ax_3d.set_ylabel("Y")
ax_3d.set_zlabel("Potential")

plt.tight_layout()
plt.show()

# ===================== (e) Gradient (Quiver) of Potential Field =====================
# Calculate gradient of the potential field
V, U = np.gradient(P_total, x[1] - x[0], y[1] - y[0])  # spacing important

plt.figure(figsize=(8, 6))
plt.quiver(X, Y, -U, -V)
plt.title("Gradient (Quiver) of the Potential Field")
plt.xlabel("X")
plt.ylabel("Y")
plt.grid(True)
plt.axis('equal')
plt.tight_layout()
plt.show()
