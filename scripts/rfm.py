import numpy as np
from numpy.random import laplace

def laplace_kernel(X, M, sigma):
    n = len(X)
    K = np.zeros((n,n))

    for i in range(n):
        for j in range(n):
            diff = X[j] - X[i]
            dist = np.sqrt(np.transpose(diff) @ M @ diff)
            K[i,j] = np.exp(-dist/sigma)
    return K

def laplace_gradient(x, M, center,  sigma):
    diff = x - center
    dist = np.sqrt(np.transpose(diff) @ M @ diff)
    if dist == 0:
        v = np.zeros(len(x))
        return v

    unit_v = (M @ diff)/dist
    simi = np.exp(-dist/sigma)
    gradient = unit_v * (-simi/sigma)

    return gradient


def pred_gradient(x, X, M, weights, sigma):
    num = len(x)
    total = np.zeros(num)
    for i in range(len(X)):
        gradient = laplace_gradient(x, M, X[i], sigma)
        total += gradient * weights[i]
    return total

def pred_fit(K, y, reg):
    I = np.eye(len(K))
    weights = np.linalg.solve((K + I*reg), y)
    return weights

def AGOP(X, M, weights, sigma):
    n,d = X.shape
    A = np.zeros((d,d))
    for row in X:
        g = pred_gradient(row, X, M, weights, sigma)
        B = np.outer(g,g)
        A += B
    A = A/n
    return A

def calc_sig(X, M):
    n = len(X)
    distances = []

    for i in range(n):
        for j in range(i+1, n):
            diff = X[j] - X[i]
            dist = np.sqrt(np.transpose(diff) @ M @ diff)
            if dist > 0:
                distances.append(dist)
    if len(distances) == 0:
        raise ValueError("The learned metric has collapsed.")
    return np.median(distances)

def recur_rfm(X, M, y, sigma, reg, rounds):
    if rounds == 0:
        return M 
    rounds -= 1
    sigma = calc_sig(X, M)

    K = laplace_kernel(X, M, sigma)
    weights = pred_fit(K, y, reg)
    A = AGOP(X, M, weights, sigma)
    M = A

    return recur_rfm(X, M, y, sigma, reg, rounds)


"""
X = np.array([[0,0], [3,4]])
M = np.eye(2)
y = np.array([0,1])
sigma = calc_sig(X,M)
reg = 0.1
rounds = 2

R = recur_rfm(X, M, y, sigma, reg, rounds)
print(R)
"""


if __name__ == "__main__":
    with np.load("data/layer20_train.npz") as data:
        X_train = data["X_train"]
        y_train = data["y_train"]

    M = np.eye(X_train.shape[1])
    sigma = calc_sig(X_train, M)
    reg = 0.1
    rounds = 2

    A = recur_rfm(X_train, M, y_train, sigma, reg, rounds)

    e_val, e_vec = np.linalg.eigh(A)
    direction = e_vec[:, -1]
    proj = X_train @ direction

    if(proj[y_train == 1].mean() < proj[y_train == 0].mean()):
        direction = -direction
    proj = X_train @ direction

    np.save("data/layer20_direction_rfm.npy", direction)

    dirr = np.load("data/layer20_direction_rfm.npy")
    print(dirr.shape)
    print(proj[y_train == 1].mean())
    print(proj[y_train == 0].mean())




"""
print(proj)
print(direction.shape)
print(proj[y_train == 1].mean())
print(proj[y_train == 0].mean())


matrix = np.array([[0,0],[3,4]])
K = laplace_kernel(matrix, 5)
weights = pred_fit(K, [0,1], 0.1)
# print(K @ weights)

x = np.array([3.0,4.0])
center = np.array([0.0,0.0])
# print(laplace_gradient(x, center, 5))

# print(pred_gradient(x,matrix,weights, 5))

A = AGOP(matrix, weights, 5)
e_val, e_vec = np.linalg.eigh(A)
proj = matrix @ e_vec[:, -1]
print(proj)


"""
