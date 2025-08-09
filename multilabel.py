import numpy as np
import matplotlib.pyplot as plt
import skimage.segmentation as seg
from skimage import io
from skimage.color import rgb2lab



# Import original image and image with seeds
img = io.imread('images/railway.png')
imgs = io.imread('images/railway_s.png')


# Keep only the pixels that are different from the original image
seed = imgs.copy()
seed[seed[:,:,0] == img[:,:,0]] = 0
seed[seed[:,:,1] == img[:,:,1]] = 0
seed[seed[:,:,2] == img[:,:,2]] = 0
# Pixels of object 1
seed1 = seed.copy()
seed1[seed1[:,:,0] < 255] = 0
# Pixels of object 2
seed2 = seed.copy()
seed2[seed2[:,:,1] < 255] = 0
# Pixels of the background
seed3 = seed.copy()
seed3[seed3[:,:,2] < 255] = 0


# Superpixels
img_lab = rgb2lab(img)
segments = seg.slic(img_lab, n_segments=100, compactness=10)
nb_segments = np.max(segments)


# Similarity matrix
W = np.zeros((nb_segments, nb_segments))
beta = 1e-3

# Check if the pixel has a neighbor in a different superpixel
n = img.shape[0]
m = img.shape[1]
def neighborhood(i, j):
    neighbors = list()
    if i>0 and segments[i-1, j] != segments[i, j]:
        neighbors.append(segments[i-1, j])
    if i<n-1 and segments[i+1, j] != segments[i, j]:
        neighbors.append(segments[i+1, j])
    if j>0 and segments[i, j-1] != segments[i, j]:
        neighbors.append(segments[i, j-1])
    if j<m-1 and segments[i, j+1] != segments[i, j]:
        neighbors.append(segments[i, j+1])
    return neighbors
    
    
# Pre-compute mean values for each superpixel
mean_values = np.array([np.mean(img[segments == k]) for k in range(1, nb_segments+1)])

# Pre-compute neighbors for each pixel
neighbors = np.zeros((n, m), dtype=object)
for i in range(n):
    for j in range(m):
        neighbors[i, j] = neighborhood(i, j)

# Calculate similarity matrix
for i in range(n):
    for j in range(m):
        if len(neighbors[i, j]) > 0:
            k = segments[i, j]
            xk = mean_values[k-1]
            for l in neighbors[i, j]:
                xl = mean_values[l-1]
                W[k-1, l-1] = W[l-1, k-1] = np.exp(-beta * np.linalg.norm(xk - xl)**2)
        
        
        
            
# Normalize the similarity matrix
W = W / np.max(W)

# Compute the propagation matrix
P = W / np.sum(W, axis=1)[:, None]

# labels = {1, 2, 3}
l = list() # labeled superpixels
u = list() # unlabeled superpixels
F = np.zeros((nb_segments, 3))

# Initialize the labels
for i in range(nb_segments):
    # Proportion of colored pixels from object 1
    label1 = np.sum(seed1[segments == i+1] != 0) / np.sum(segments == i+1)
    # Proportion of colored pixels from object 2
    label2 = np.sum(seed2[segments == i+1] != 0) / np.sum(segments == i+1)
    # Proportion of colored pixels from the background
    label3 = np.sum(seed3[segments == i+1] != 0) / np.sum(segments == i+1)
    if label1 == label2 == label3 == 0:
        u.append(i)
    elif label1 == max(label1, label2, label3):
        F[i][0] = label1
        l.append(i)
    elif label2 == max(label1, label2, label3):
        F[i][1] = label2
        l.append(i)
    elif label3 == max(label1, label2, label3):
        F[i][2] = label3
        l.append(i)
        
        
# Label propagation
n = 100
Pul = P[u][:, l]
Puu = P[u][:, u]
for i in range(n):
    Fu_old = F[u].copy()
    F[u] = Pul @ F[l] + Puu @ Fu_old
    if np.all(F[u] == Fu_old):
        print("Convergence at iteration", i)
        break
    

y = np.argmax(F, axis=1) + 1

# Segmented image
img_seg = np.zeros(img.shape).astype(np.uint8)
for i in range(nb_segments):
    if y[i] == 1:
        img_seg[segments == i+1] = [255, 0, 0]
    elif y[i] == 2:
        img_seg[segments == i+1] = [0, 255, 0]
    elif y[i] == 3:
        img_seg[segments == i+1] = [0, 0, 255]

# Display original image and segmented image
fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(imgs)
ax[0].set_title('Original image')
ax[1].imshow(img_seg)
ax[1].set_title('Segmented image')
plt.show()











