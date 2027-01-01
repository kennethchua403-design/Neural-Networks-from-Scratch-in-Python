# Neural Network from Scratch
A fully functioning artificial neural network built from scratch in raw Python (no TensorFlow or PyTorch), coded manually using mathematical operations and basic Python programming tools with NumPy

This is a guided project-based learning project, following the book "Neural Networks from Scratch in Python" authored by Harrison Kinsley and Daniel Kukieła, as the framework for the concepts and code, while independently researching, debugging problems along the framework and adding addition features, which includes the Frontend interface of the system, allowing users to interact directly with the program

The goal is to understand what happens inside a neural network, beyond the “black box” of high-level libraries, by implementing each component (layers, activation functions, forward pass) from scratch. This project is part of my effort to build a solid foundation of understanding in machine learning.

# Clothing Classifier 

This program is able to **identify the fashion items type**. 

<img width="1269" height="952" alt="image" src="https://github.com/user-attachments/assets/51c73443-e9cc-4854-a0bd-4b381d5acd6b" />

Users will upload an image of a fashion item into the program, which leads to the result of the program showing the model's top 3 predictions with confidence scores, and the 28×28 greyscale version of the image that the model actually sees.


## Neural network system flow

Fashion MNIST images ──► TRAINING PROGRAM.py ──► fashion_mnist.model ──► PREDICTION PROGRAM.py ──► Results
   (data loading)          (training)             (saved weights)         (User Uploads Image)               

## 1. Fashion MNIST Data Loading
This Neural Network is trained using the **Fashion MNIST dataset** which includes 70,000 **28 × 28 pixel greyscale** image of one item in 10 categories. This helps the program to recognise **10 different clothing items**. Each one has a numeric label, which is what the model learns and predicts internally

<img width="767" height="789" alt="image" src="https://github.com/user-attachments/assets/7d3cf43c-8ab4-43c2-a007-92ef3a38ed5b" />

The 10 categories (label: item):

```
0: T-shirt/top    5: Sandal
1: Trouser        6: Shirt
2: Pullover       7: Sneaker
3: Dress          8: Bag
4: Coat           9: Ankle boot

```

### Fashion MNIST Data Loading.py
The Fashion MNIST Dataset must be loaded in order to train the neural network
**Run Fashion MNIST Data Loading.py once** to download the dataset
---

## 2. Training Program (`02- TRAINING PROGRAM.py`)

The network is trained using the **Fashion MNIST files**. All **70,000 images** go through the network: 60,000 for learning and 10,000 for testing after each round. One full round through the training images is called an **epoch**, and the network is trained for **10 epochs** in batches of 128 images.

### Neural Network basic architecture

<img width="1785" height="1004" alt="network_architecture_dark" src="https://github.com/user-attachments/assets/92a83acd-e1cd-436f-9372-b93711eeaee8" />


The network has **118,282 weights and biases** in total. The biggest probability in the output is the neural network's prediction.

### Functions and methods used in the program

**Functions**

| Function | Purpose |
|---|---|
| `load_mnist_dataset()` | Reads the image files and their labels from the folders |
| `create_data_mnist()` | Loads the training and test sets |

**Layers and activations**

1. `Layer_Dense`: Multiplies inputs by weights and adds biases
2. `Activation_Relu`: Turns negative values into 0
3. `Activation_Softmax`: Turns outputs into probabilities and picks the biggest
4. `Layer_Input`: Passes the image into the first layer

**Loss, optimizer and accuracy**

1. `Loss_CategoricalCrossentropy`: Measures how wrong the guesses are
2. `Activation_Softmax_Loss_CategoricalCrossentropy`: A faster way to work out the corrections
3. `Optimizer_Adam`: Adjusts the weights to reduce the error
4. `Accuracy_Categorical`: Counts how many guesses are correct
**The `Model` class**

**Classes defined but not called**

The program also defines the following classes, but the Finalized Model (02- TRAINING PROGRAM) does not call them. They are included so the same code can be reused for other types of neural networks.

1. `Layer_Dropout`: Randomly switches off some neurons during training to reduce overfitting
2. `Activation_Sigmoid`: Squashes each output to a value between 0 and 1, for yes/no predictions
3. `Activation_Linear`: Passes values through unchanged, for predicting numbers (regression)
4. `Loss_BinaryCrossentropy`: Measures the error of yes/no predictions
5. `Loss_MeanSquaredError`: Measures the error of number predictions
6. `Accuracy_Regression`: Checks how close a predicted number is to the real number

### How one training step works
1. A batch of 128 images goes **forward** through the network and produces guesses.
2. The **loss** measures how wrong the guesses are, and the **accuracy** counts how many are right.
3. The error is sent **backward** through the network to find which weights caused it.
4. The **Adam optimizer** adjusts the weights slightly to reduce the error.

This repeats for 469 batches per epoch, and for 10 epochs. After each epoch the network is tested on the 10,000 test images, without changing its weights.

### Training results

<img width="881" height="195" alt="Screenshot 2027-01-01 174026" src="https://github.com/user-attachments/assets/8eb7f149-8dcb-4fd7-b2c0-861cdb257672" />

The network reaches an accuracy of 90.7% on the training images and 87.8% on the 10,000 test images. Its loss was 0.253 on the training images and 0.346 on the test images after 10 epoch


### Saving the weights and data
When training finishes, `fashion_mnist.model` is created. Training takes a while because it runs on the CPU. Run it once, then use the prediction program.. The file contains:

- the **learned weights and biases** (what the network has learned)
- the **network structure** (the layers and their order)
- the optimizer settings and the loss and accuracy objects

It does not contain the training images or labels.

## 3. Prediction Program (`app.py`)

### What it does
The prediction program uses the **trained network from the training program** to identify new images. When it starts, it loads `fashion_mnist.model`, so it already has all the weights the network learned and does not need to train again.

The user **uploads a new image** on a web page (built with Gradio), and the program replies with what the item is

<img width="1868" height="662" alt="image" src="https://github.com/user-attachments/assets/49bcab64-0be2-41ea-8ced-87d68881afab" />

The Program successfully classify the clothing item (Trousers) correctly!

<img width="1607" height="942" alt="image" src="https://github.com/user-attachments/assets/21be61f8-85ab-41b2-a667-92de2307f266" />


### How an uploaded image is prepared
The network only understands **28 × 28 greyscale images** in the same format as its training data, so the program converts every images uploaded automatically:

1. Transparent areas of a PNG are placed on white background.
2. The image is converted to **greyscale**.
3. The image is shrunk to **28 × 28 pixels**.
4. The colours are **inverted** if the background is light, because the training images have dark backgrounds. The user can choose *Auto-detect*, *Light background* or *Dark background*.
5. The image is **flattened** into 784 numbers and **scaled** to -1 to 1, exactly as in training.

### How the prediction is made
1. The 784 numbers go through the network, using the weights loaded from `fashion_mnist.model`.
2. The network outputs 10 probabilities, one per clothing type.
3. The highest probability is chosen, and its label is shown in the result sentence.


### Running the prediction program
```
pip install numpy opencv-python pillow gradio
python app.py
```
`app.py` and `fashion_mnist.model` must be in the same folder. Open the address shown in the terminal (usually `http://127.0.0.1:7860`) and upload an image.

### Limitations
Limitations of the system include its **Limited training scope**. Since The network was trained only on Fashion MNIST images, which were prepared in controlled conditions rather than taken naturally. Every image is artificially formatted to be small and centred, and shows a single item photographed from the front on a plain background, contrary to Real-world images where items are photographed from other angles, appear in busy scenes, or are worn by people. These images are far from what the network learned and is expecting, so the chance of an inaccurate prediction is much higher.

02 - The network only knows the **10 categories** above. Anything else will be labelled as the closest of the 10.

