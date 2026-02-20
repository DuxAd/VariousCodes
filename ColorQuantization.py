from PIL import Image
import sklearn.cluster
import numpy as np
import matplotlib.pyplot as plt

## A Python implementation of Color Quantization using the K-Means clustering algorithm 
## to reduce image color depth while preserving visual quality.

path_image = NAME_OF_THE_FILE
image_brut = Image.open(path_image)
image = np.array(image_brut)
width, height, p = image.shape

pixels = image.reshape(width*height, p)

nb_color = 5
Modele = sklearn.cluster.KMeans(n_clusters=nb_color,n_init="auto").fit(pixels)

cluster = np.round(Modele.cluster_centers_)

pixels_reduit = Modele.cluster_centers_[Modele.labels_]

image_reduite = np.reshape(pixels_reduit, (width, height,3))

image_reduite = image_reduite.astype(int)
plt.imshow(image_reduite)
plt.show()
