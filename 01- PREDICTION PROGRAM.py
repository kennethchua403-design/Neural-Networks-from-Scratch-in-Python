import numpy as np
import os
import cv2
import pickle
import gradio as gr          
from PIL import Image        

class Layer_Dense:
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.dot(inputs, self.weights) + self.biases


class Activation_Relu:
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.maximum(0, inputs)


class Layer_Input:
    def forward(self, inputs):
        self.output = inputs


class Activation_Softmax:
    def forward(self, inputs):
        self.inputs = inputs
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output = probabilities

    def predictions(self, outputs):
        return np.argmax(outputs, axis=1)

class Loss_CategoricalCrossentropy:
    pass



class Optimizer_Adam:
    pass



class Accuracy_Categorical:
    pass




class Activation_Softmax_Loss_CategoricalCrossentropy:
    pass



class Model:

    def forward(self, X):
        self.input_layer.forward(X)

        for layer in self.layers:
            layer.forward(layer.prev.output)

        return layer.output

    def predict(self, X):
        return self.forward(X)   

    # Loads and returns a model
    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            model = pickle.load(f)
        return model


fashion_mnist_labels = {
    0: 'T-shirt/top',
    1: 'Trouser',
    2: 'Pullover',
    3: 'Dress',
    4: 'Coat',
    5: 'Sandal',
    6: 'Shirt',
    7: 'Sneaker',
    8: 'Bag',
    9: 'Ankle boot'
}

# Load the trained model once when system starts
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fashion_mnist.model')

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f'Could not find {MODEL_PATH}. Put fashion_mnist.model in the same folder as this script.')

model = Model.load(MODEL_PATH)

# Background options for the radio button
AUTO = 'Auto-detect'
LIGHT_BG = 'Light background (dark item on white/paper)'
DARK_BG = 'Dark background (like the Fashion-MNIST dataset)'


def to_gray_28x28(img):  #Handles image with PNG cut-outs

    if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
        rgba = img.convert('RGBA')
        white = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(white, rgba)

    gray = np.array(img.convert('L'))                                  # Greyscale
    return cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)    # Shrink to 28 x 28


def needs_invert(gray28):
    # Model is trained on light objects with dark background
    border = np.concatenate([gray28[0, :], gray28[-1, :], gray28[:, 0], gray28[:, -1]]) # Checks if the border of the image is bright, the background is light
    return border.mean() > 127 #Returns True


def predict_image(img, background):
    if img is None:
        return 'Please upload an image first.', None, None

    gray28 = to_gray_28x28(img)

    if background == LIGHT_BG:
        invert = True
    elif background == DARK_BG:
        invert = False
    else:
        invert = needs_invert(gray28)

    if invert:
         gray28 = 255 - gray28

    # Flatten to one row of 784 values and scale to the range -1 to 1 to fit the layers
    image_data = (gray28.reshape(1, -1).astype(np.float32) - 127.5) / 127.5

    confidences = model.predict(image_data)
    predictions = model.output_layer_activation.predictions(confidences)
    class_id = int(predictions[0])
    confidence = float(confidences[0][class_id])

    name = fashion_mnist_labels[class_id].lower()
    article = 'an' if name[0] in 'aeiou' else 'a'
    message = f'The image you uploaded shows {article} {name}.'
    if confidence < 0.5:
        message += '\n(The model is not very confident about this one.)'

    scores = {fashion_mnist_labels[i]: float(p) for i, p in enumerate(confidences[0])}

    # Enlarged preview of exactly what the network sees
    preview = cv2.resize(gray28, (224, 224), interpolation=cv2.INTER_NEAREST)

    return message, scores, Image.fromarray(preview)


application = gr.Interface(    #Connects Python to a Webpage
    fn=predict_image,  #Connects to the backend code in 'predict_image'
    inputs=[
        gr.Image(type='pil', label='Upload a clothing image'),
        gr.Radio([AUTO, LIGHT_BG, DARK_BG], value=AUTO, label='Image background'),
    ],
    outputs=[
        gr.Textbox(label='Result'),
        gr.Label(num_top_classes=3, label='Top predictions'),
        gr.Image(label='28 x 28 Pixels Greyscale image', type='pil'),
    ],
    title='Image Classifier',
    description=('Upload a picture of a single clothing item.')
)

if __name__ == '__main__':
    application.launch()
    
