import time
import numpy as np
import networkx as nx
from skimage import io, color
from skimage.graph import RAG, rag_mean_color
from skimage.segmentation import slic, mark_boundaries, quickshift
from matplotlib import pyplot as plt
import scipy.sparse as sp

class LabelPropagation:
    def __init__(self, src_img, r_img, b_img, num_segments=500, max_iter=100, beta=0.1):
        self.src_img = src_img
        self.r_img = r_img
        self.b_img = b_img
        self.img_lab = color.rgb2lab(src_img)
        self.beta = beta
        self.num_segments = num_segments
        self.max_iter = max_iter
        # self.segments = slic(self.img_lab, n_segments=self.num_segments, compactness=10.0)
        self.segments = quickshift(self.src_img, kernel_size=3, max_dist=6, ratio=0.5)
        self.segments += 1
        self.initialize_labels()
        print("Done initializing labels")


    def initialize_labels(self):
        num_segments = np.max(self.segments)
        self.labels = np.zeros(num_segments)
        # Count the number of marked pixels in each superpixel
        counts_r = np.bincount(self.segments[self.r_img[:,:,0] != self.src_img[:,:,0]])
        counts_b = np.bincount(self.segments[self.b_img[:,:,0] != self.src_img[:,:,0]])
        counts_r = counts_r[1:]
        counts_b = counts_b[1:]
        # Pad counts_r and counts_b to the correct length
        counts_r = np.pad(counts_r, (0, num_segments - len(counts_r)))
        counts_b = np.pad(counts_b, (0, num_segments - len(counts_b)))
        # Calculate the total number of pixels in each superpixel
        counts_total = np.bincount(self.segments.flatten(), minlength=num_segments)
        counts_total = counts_total[1:]
        # Calculate the proportion of marked pixels
        proportions_r = counts_r / counts_total
        proportions_b = counts_b / counts_total
        # Assign labels based on the proportion of marked pixels
        self.labels = proportions_r - proportions_b



    def gaussian_similarity(self, sp1, sp2):
        return np.exp(-self.beta * np.linalg.norm(sp1 - sp2) ** 2) + np.finfo(float).eps

    def build_adjacency_matrix(self):
        num_segments = np.max(self.segments)
        M = np.zeros((num_segments, num_segments))

        # Calculate the mean color of each superpixel
        mean_colors = np.array([np.mean(self.img_lab[self.segments == i], axis=0) for i in range(1, num_segments + 1)])

        for r in range(self.src_img.shape[0]):
            for c in range(self.src_img.shape[1]):
                cur_superpixel = self.segments[r, c] - 1

                for dr, dc in [(0, 1), (1, 0)]:
                    nei_r, nei_c = r + dr, c + dc

                    if (
                        0 <= nei_r < self.src_img.shape[0] and
                        0 <= nei_c < self.src_img.shape[1] and
                        self.segments[nei_r, nei_c] != self.segments[r, c]
                    ):
                        nei_superpixel = self.segments[nei_r, nei_c] - 1
                        M[cur_superpixel, nei_superpixel] = self.gaussian_similarity(mean_colors[cur_superpixel], mean_colors[nei_superpixel])
                        M[nei_superpixel, cur_superpixel] = M[cur_superpixel, nei_superpixel]

        return M

    # def build_adjacency_matrix(self):
    #     # Create a region adjacency graph
    #     rag = rag_mean_color(self.img_lab, self.segments, mode='similarity')
    #     M = nx.adjacency_matrix(rag, weight='weight')
    #     return M


    def propagation_matrix(self):
        W = self.build_adjacency_matrix()
        W = W / np.max(W)
        row_sums = W.sum(axis=1)
        # Build the propagation matrix as a sparse matrix
        P = sp.csr_matrix(W / row_sums if row_sums.all() else 1, dtype=np.float32)
        return P

    def label_propagation(self):
        P = self.propagation_matrix()
        # Initialize y_u to the labeled superpixels
        y_u = self.labels[:]
        i = 0
        for _ in range(self.max_iter):
            i += 1
            y_prev = y_u[:]
            # Update unlabeled superpixels using the formula
            y_u = P @ y_u
            y_u[self.labels != 0] = self.labels[self.labels != 0]
            # Check for convergence
            if np.linalg.norm(y_u - y_prev) < 1e-3:
                print("Converged after", i, "iterations")
                break

        # Update the labels with the new values of y_u
        self.labels = np.sign(y_u)



    def color_superpixels(self):
        colored_img = self.src_img.copy()
        self.label_propagation()
        for i in range(1, np.max(self.segments) + 1):
            colored_img[self.segments == i] = [255, 0, 0] if self.labels[i - 1] == 1 else [0, 0, 255]
        return colored_img


if __name__ == "__main__":
    # print("Running Label Propagation")
    # print("Indicate the source image, the foreground marked image and the background marked image")
    # src_path = input("path to source image: ")
    # r_path = input("path to foreground marked image: ")
    # b_path = input("path to background marked image: ")
    # src_img = io.imread(src_path)
    # r_img = io.imread(r_path)
    # b_img = io.imread(b_path)

    src_img = io.imread("images/barbara.png")
    r_img = io.imread("images/barbara_r.png")
    b_img = io.imread("images/barbara_b.png")

    start = time.time()
    lp = LabelPropagation(src_img, r_img, b_img)
    res_img = lp.color_superpixels()
    end = time.time()
    print("Time taken:", end - start)
    # plot original image, superpixels-image and resulting image
    fig, ax = plt.subplots(1, 3)
    ax[0].imshow(src_img)
    ax[1].imshow(mark_boundaries(src_img, lp.segments))
    ax[2].imshow(res_img)
    plt.show()


