import matplotlib.pyplot as plt
import numpy as np

# Parameters for attraction and repulsion potentials
a1, a2 = 1.0, 0.5  
destination = np.array([1.5, 1.5]) 
obstacles = np.array([[-1, -1], [0, 1], [2, 0]])  

# Parameters for agent collision avoidance
d_ij_min = 1.0  # Minimum distance between agents

agent_positions = np.array([
    [-3, -2],
    [-2.5, -1.5],
    [-3.5, -1],
    [-2, -2.5],
    [-3, -3]
])

num_agents = len(agent_positions)  # Number of agents
 # Initial positions of agents

# Grid
X = np.linspace(-4, 4, 40)
Y = np.linspace(-4, 4, 40)
X, Y = np.meshgrid(X, Y)

def phi_rep(r):
    return a1 / (a2 + r)  

def phi_att(r):
    return r 

def collision_avoidance_term(p_i, agent_positions, d_ij_min):
    """
    Add the collision avoidance term for agent `i` with respect to all other agents.
    """
    rep_term = np.zeros(2)
    for j, p_j in enumerate(agent_positions):
        if np.array_equal(p_i, p_j):
            continue  # Skip if it's the same agent
        r_ij = p_i - p_j
        dist_ij = np.linalg.norm(r_ij)
        if dist_ij < d_ij_min:  # Only apply repulsion if the distance is less than the minimum allowed
            # Add repulsion term: (||p_i - p_j|| - d_ij)^2
            rep_term += 2 * (dist_ij - d_ij_min) * r_ij / (dist_ij + 1e-6)
    return rep_term

# Total potential field (2D)
P_total = np.zeros_like(X)

for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        p = np.array([X[i, j], Y[i, j]])

        P = phi_att(np.linalg.norm(p - destination))  

        for c in obstacles:
            P += phi_rep(np.linalg.norm(p - c))

        P_total[i, j] = P

# Gradient of the potential field
U = np.zeros_like(X)
V = np.zeros_like(Y)

for i in range(X.shape[0]):
    for j in range(X.shape[1]):
        p = np.array([X[i, j], Y[i, j]])

        r_attr = p - destination
        grad_attr = r_attr / (np.linalg.norm(r_attr) + 1e-6) 

        grad_rep = np.zeros(2)
        for c in obstacles:
            r_rep = p - c
            dist = np.linalg.norm(r_rep) + 1e-6
            grad_rep += (-a1 / (a2 + dist)**2) * (r_rep / dist)

        grad_total = grad_attr + grad_rep
        U[i, j] = -grad_total[0]  
        V[i, j] = -grad_total[1]  

plt.figure(figsize=(8, 6))

# Plot arrows for the gradient field
plt.quiver(X, Y, U, V, color='blue', scale=30, width=0.003)

# Plot obstacles and destination
plt.scatter(obstacles[:, 0], obstacles[:, 1], c='red', edgecolors='black', s=100, label='Obstacole')
plt.scatter(*destination, c='green', s=100, label='Destinație')

plt.title("Fig 1: Potential Field")
plt.xlabel("X")
plt.ylabel("Y")
plt.axis('equal')
plt.grid(False) 
plt.legend()
plt.tight_layout()
plt.show()

# ========== Exercise 3 ii) - Multi-Agent Trajectory with Collision Avoidance ==========

T = 0.05
steps = 300

# Store agent trajectories
trajectories = [agent_positions.copy()]

# Move agents
for _ in range(steps):
    new_positions = agent_positions.copy()
    for i, p_i in enumerate(agent_positions):
        # Calculate gradients for attraction and repulsion
        r_attr = p_i - destination
        grad_attr = r_attr / (np.linalg.norm(r_attr) + 1e-6)

        grad_rep = np.zeros(2)
        for c in obstacles:
            r_rep = p_i - c
            dist = np.linalg.norm(r_rep) + 1e-6
            grad_rep += (-a1 / (a2 + dist)**2) * (r_rep / dist)

        # Add collision avoidance term
        grad_coll = collision_avoidance_term(p_i, agent_positions, d_ij_min)

        grad_total = grad_attr + grad_rep + grad_coll
        u = -grad_total  # Control action
        new_positions[i] = p_i + T * u  # Update position

    agent_positions = new_positions
    trajectories.append(agent_positions.copy())

# Convert to numpy for easy plotting
trajectories = np.array(trajectories)

# Plot the trajectories
plt.figure(figsize=(8, 6))

plt.quiver(X, Y, U, V, color='blue', scale=30, width=0.003)
plt.scatter(obstacles[:, 0], obstacles[:, 1], c='red', edgecolors='black', s=100, label='Obstacole')
plt.scatter(*destination, c='green', s=100, label='Destinație')

# Plot the trajectories of all agents
for i in range(num_agents):
    plt.plot(trajectories[:, i, 0], trajectories[:, i, 1], color='red')

plt.title("Fig 2: Multi-Agent Trajectories with Collision Avoidance")
plt.xlabel("X")
plt.ylabel("Y")
plt.axis('equal')
plt.grid(False)
plt.legend()
plt.tight_layout()
plt.show()


import matplotlib.animation as animation

# Creează figura
fig, ax = plt.subplots(figsize=(8, 6))

# Fundal: câmp vectorial
ax.quiver(X, Y, U, V, color='blue', scale=30, width=0.003)

# Obstacole și destinație
ax.scatter(obstacles[:, 0], obstacles[:, 1], c='red', edgecolors='black', s=100, label='Obstacole')
ax.scatter(*destination, c='green', s=100, label='Destinație')

# Setări grafice
ax.set_title("Animație: Mișcarea Agenților cu Evitare de Coliziune")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_aspect('equal')
ax.grid(False)
ax.legend()
plt.tight_layout()

# Inițializează punctele pentru fiecare agent
agent_dots = [ax.plot([], [], 'ro')[0] for _ in range(num_agents)]  # 'ro' = red circle

# Funcție de inițializare
def init():
    for dot in agent_dots:
        dot.set_data([], [])
    return agent_dots

# Funcție care actualizează poziția în fiecare frame
def update(frame):
    positions = trajectories[frame]
    for i, dot in enumerate(agent_dots):
        dot.set_data([positions[i, 0]], [positions[i, 1]])

    return agent_dots

# Creează animația
ani = animation.FuncAnimation(fig, update, frames=len(trajectories), init_func=init,
                              interval=50, blit=True)

plt.show()
