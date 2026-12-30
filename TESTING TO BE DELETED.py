def Matplotlib_visualize():

    import cv2
    import matplotlib.pyplot as plt
    image_data = cv2.imread('fashion_mnist_images/train/0/0010''.png',cv2.IMREAD_UNCHANGED)
    plt.imshow(image_data)
    plt.show()

Matplotlib_visualize()
