import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import scipy.spatial as sp
import skimage as sk

n = 461

original = np.array(Image.open(f"npy/input_images/input_img_{n}.png"))
gt = np.array(Image.open(f"npy/input_GT/GT_img_{n}.png"))

edges = sk.feature.canny(original, sigma=5)
points = np.column_stack(np.nonzero(edges))
points = points[::10]

vor = sp.Voronoi(points)

if True:
    print(vor.ridge_vertices)
    print(len(vor.ridge_vertices))

    editable_ridge = vor.ridge_vertices.copy()

    for i in range(len(vor.vertices) - 1, -1, -1):
        a, b = vor.ridge_vertices[i]

        x1, y1 = vor.vertices[a]
        x2, y2 = vor.vertices[b]

        delete = False

        for j in [x1, x2, y1, y2]:
            if j < 0 or j > 255:
                delete = True

        x1, x2, y1, y2 = int(x1), int(x2), int(y1), int(y2)

        if not delete:
            if original[x1, y1] != 255:
                delete = True
            if original[x2, y2] != 255:
                delete = True

        if delete:
            editable_ridge.pop(i)

    # editable_ridge = np.array(editable_ridge)

    # plt.plot(editable_ridge[:, 0], editable_ridge[:, 1])

    print(len(editable_ridge))

    vor.ridge_vertices = editable_ridge

    fig = plt.figure(figsize=(8, 8), dpi=32)
    ax = fig.add_subplot(111)
    ax.set_axis_off()

    for v1, v2 in editable_ridge:
        if v1 >= 0 and v2 >= 0:  # finite only
            p1 = vor.vertices[v1]
            p2 = vor.vertices[v2]

            if 0 <= int(p1[0]) <= 255 and 0 <= int(p1[1]) <= 255 and 0 <= int(p2[0]) <= 255 and 0 <= int(p2[1]) <= 255:
                if original[int(p1[0]), int(p1[1])] > 0 and original[int(p2[0]), int(p2[1])] > 0:
                    ax.plot([p1[0], p2[0]], [p1[1], p2[1]], 'b-')


    plt.tight_layout()
    plt.xlim(0, 256)
    plt.ylim(0, 256)
    plt.savefig(f"output_figures/TEST_TEMP/voronoi_{n}.png")

exit()

sp.voronoi_plot_2d(vor, show_vertices=False, point_size=4)
plt.xlim(0, 256)
plt.ylim(0, 256)
plt.tight_layout()
plt.axis('off')
plt.savefig(f"output_figures/TEST_TEMP/voronoi_pre_{n}.png")

exit()

sp.voronoi_plot_2d(vor, show_vertices=False, point_size=0)
plt.show()
