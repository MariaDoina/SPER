import numpy as np
import itertools
import casadi as ca
import matplotlib.pyplot as plt
from scipy.special import comb
from scipy.integrate import quad

#a)
# define the Bezier basis function of index i and degree n, at time instant t
def B(i, n, t):
    return comb(n, i) * (t**i) * ((1 - t)**(n - i))

# construct the Bezier curve from control points P, at time instant t
def z(t, P):
    n = P.shape[0] - 1
    return sum(P[i] * B(i, n, t) for i in range(n + 1))

# Define waypoints and times
W = np.array([
    [0, 0],
    [1, 2],
    [3, 1],
    [4, 2],
    [5, 1]
])
tw = [0, 0.4, 0.6, 0.8, 1]
m = np.shape(W)[0]

n_values = range(m, m + 10)
lengths = []

for n in n_values:
    solver = ca.Opti()
    P = solver.variable(2, n + 1)
    epsilon = solver.variable(1)

    def path_energy(P):
        integral_sum = 0
        for i, k in itertools.product(range(n - 1), range(n - 1)):
            integrand = (P[:, i + 1] - P[:, i]).T @ (P[:, k + 1] - P[:, k]) * n**2 * quad(lambda t: B(i, n - 1, t) * B(k, n - 1, t), 0, 1)[0]
            integral_sum += integrand
        return integral_sum

    solver.minimize(path_energy(P) + 100 * epsilon)

    for j in range(m):
        Bs = [B(i, n, tw[j]) for i in range(n + 1)]
        solver.subject_to(P @ Bs == W[j, :])

    solver.subject_to(epsilon >= 0)
    for i in range(n + 1):
        solver.subject_to(P[:, i] <= epsilon)
        solver.subject_to(P[:, i] >= -epsilon)

    solver.solver('ipopt')
    sol = solver.solve()

    P_opt = sol.value(P)
    t_values = np.linspace(0, 1, 100)
    trajectory = np.array([z(t, P_opt.T) for t in t_values])

    # Calculate total path length for the optimized trajectory
    diffs = np.diff(trajectory, axis=0)
    total_length = np.sum(np.linalg.norm(diffs, axis=1))
    lengths.append(total_length)
    


    # plt.figure(figsize=(8, 6))
    # # Curba Bézier
    # plt.plot(trajectory[:, 0], trajectory[:, 1], 'b-', label='Bezier curve')
    # # Punctele de control și poligonul de control
    # plt.plot(P_opt[0, :], P_opt[1, :], 'r--', marker='o', label='Control polygon')
    # # Waypoints
    # plt.plot(W[:, 0], W[:, 1], 'bo', label='Waypoints')
    # plt.title(f'Bezier curve cu {n+1} puncte de control')
    # plt.legend()
    # plt.grid(True)
    # plt.axis('equal')
    # plt.show()




#b)
def plot_bezier_curve(trajectory, Pval, W=None, title='unspecified'):
    plt.figure(figsize=(8, 6))
    plt.plot(trajectory[:, 0], trajectory[:, 1])
    plt.plot(Pval[:, 0], Pval[:, 1], 'o--', color='red')
    if W is not None:
        plt.scatter(W[:, 0], W[:, 1], color='blue')

    plt.title(title)
    plt.xlabel('X')
    plt.ylabel('Y')
    if W is not None:
        plt.legend(['Bezier curve', 'Control polygon', 'Waypoints'])
    else:
        plt.legend(['Bezier curve', 'Control polygon'])
    plt.grid(True)
    plt.show(block=False)


 # Plot the Bézier curve
plot_bezier_curve(trajectory, P_opt.T, W, title=f'Bezier curve with {n+1} control points')

# Plot path length vs number of control points
plt.figure(figsize=(8, 6))
plt.plot(list(n_values), lengths, marker='o')
plt.xlabel('Number of control points (n+1)')
plt.ylabel('Total path length')
plt.title('Path length vs number of control points')
plt.grid(True)
plt.show()