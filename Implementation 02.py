import numpy as np
import nnfs
import os
import cv2
import pickle
import copy
import gradio as gr          # NEW: web interface
from PIL import Image        # NEW: used to read the uploaded image

nnfs.init()

class Layer_Dense:
    def __init__(self, n_inputs, n_neurons, weight_regularizer_l1=0,weight_regularizer_l2=0,  #Initialize L1 & L2 to 0; change it later for required layers 
                 bias_regularizer_l1=0, bias_regularizer_l2=0):

        self.weights = 0.01 * np.random.randn(n_inputs, n_neurons)  
        self.biases = np.zeros((1, n_neurons))

        self.weight_regularizer_l1 = weight_regularizer_l1  #Use L1 and L2 Regularizer to increase Loss Penalty for Large weights and biases; Higher overfitting = higher Regu Loss
        self.weight_regularizer_l2 = weight_regularizer_l2
        self.bias_regularizer_l1 = bias_regularizer_l1
        self.bias_regularizer_l2 = bias_regularizer_l2

    def forward(self, inputs, training):
        self.inputs = inputs
        self.output = np.dot(inputs, self.weights) + self.biases

    def backward(self, dvalues): #Push gradients towards 0 in Backpropogation on each epoch; The formula is the derivative of regularization_loss
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis = 0, keepdims= True)  #Sums all the dvalues in the same neuron using the same bias; 1 Bias influces 3 different samples of a neuron
        self.dinputs = np.dot(dvalues, self.weights.T) 

        #Gradients on regulatization; Adds the Pull towards 0
        #L1 on weights
        if self.weight_regularizer_l1 > 0: #turn on regularization
            dL1 = np.ones_like(self.weights)        
            dL1[self.weights < 0] = -1  #Else = 1       Positive weight gets pushed down, Negative weight gets pushed up
            self.dweights += self.weight_regularizer_l1 * dL1   #Derivatives of L1 Weights Formula

        #L2 on weights
        if self.weight_regularizer_l2 > 0: 
            self.dweights += 2 * self.weight_regularizer_l2 * self.weights #Derivatives of L2 Weights Formula

        #L1 on bias
        if self.bias_regularizer_l1 > 0: 
            dL1 = np.ones_like(self.biases)
            dL1[self.biases < 0] = -1  #Else = 1
            self.dbiases += self.bias_regularizer_l1 * dL1   #Formula for derivatives of L1 Weights

        #L2 on bias
        if self.bias_regularizer_l2 > 0: 
            self.dbiases += 2 * self.bias_regularizer_l2 * self.biases #Derivatives of L2 Weights Formula

    def get_parameters(self):
         return self.weights, self.biases

    def set_parameters(self, weights, biases):
         self.weights = weights
         self.biases = biases

class Activation_Relu:
    def forward(self, inputs, training):
        self.inputs = inputs
        self.output = np.maximum(0, inputs)

    def backward(self, dvalues):
        self.dinputs = dvalues.copy()  #To prevent changing of original values
        self.dinputs[self.inputs < 0] = 0  #Stop Gradients with Inputs < 0 from passing through

    def predictions(self, outputs):
         return outputs
     
class Layer_Dropout:

    def __init__(self, rate):
         self.rate = 1 - rate #success rate of 0.9

    def forward(self, inputs, training): 
        self.inputs = inputs  

        #If not in the training mode, then return values
        if not training:
             self.output = inputs.copy()
             return

        #Create and scale mask
        self.binary_mask = np.random.binomial(1, self.rate, size=inputs.shape) / self.rate #Tensors of 1s and 0s to turn Dropout On/Off

         #Apply mask to output values
        self.output = inputs * self.binary_mask

    def backward(self, dvalues):
         self.dinputs = dvalues * self.binary_mask

class Layer_Input: 

     def forward(self, inputs, training):
          self.output = inputs

class Activation_Softmax:

    def forward(self, inputs, training):
        self.inputs = inputs
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True)) 
        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output = probabilities

    def backward(self, dvalues):
        self.dinputs = np.empty_like(dvalues) #Create unintialized array

        for index, (single_output, single_dvalues) in \
            enumerate(zip(self.output, dvalues)):     #single_output is the probabilities from 'forward'

            single_output = single_output.reshape(-1,1)

            #Calculate the Jacobian Matrix
            jacobian_matrix = np.diagflat(single_output) - np.dot(single_output, single_output.T)

            self.dinputs[index] = np.dot(jacobian_matrix, single_dvalues) #converts gradient with respect to the softmax input

    def predictions(self, outputs): 
         return np.argmax(outputs, axis=1)
    
class Activation_Sigmoid:

     def forward(self, inputs, training):
          self.inputs = inputs
          self.output = 1/ (1 + np.exp(-inputs)) #Revise

     def backward(self, dvalues):
          self.dinputs = dvalues * (1 - self.output) * self.output

     def predictions(self, outputs):
          return(outputs > 0.5) * 1
     
class Activation_Linear:

     def forward(self, inputs, training):
          self.inputs = inputs
          self.output = inputs

     def backward(self, dvalues):
          self.dinputs = dvalues.copy()

     def predictions(self, outputs):
          return outputs

class Optimizer_Adam:  # We will use the Adam Optimizer
    #Initialize optimizer to set settings
    def __init__(self, learning_rate=0.001, decay=0, epsilon=1e-7, beta_1=0.9, beta_2=0.999):
        self.learning_rate = learning_rate
        self.current_learning_rate = learning_rate
        self.decay = decay
        self.iterations = 0
        self.epsilon = epsilon
        self.beta_1 = beta_1
        self.beta_2 = beta_2

    #Call once before any parameter updates
    def pre_update_params(self):
        if self.decay:
            self.current_learning_rate = self.learning_rate * (1 / (1 + self.decay * self.iterations)) #Learning rate decreases to find Global Minimum
    
    def update_params(self, layer):
        #If layer does not contain cache arrays, create them and fill them with zeros
        if not hasattr(layer, 'weight_cache'):
            layer.weight_momentums = np.zeros_like(layer.weights)
            layer.weight_cache = np.zeros_like(layer.weights)
            layer.bias_momentums = np.zeros_like(layer.biases)
            layer.bias_cache = np.zeros_like(layer.biases)

        #Update momentum
        
        layer.weight_momentums = self.beta_1 * layer.weight_momentums + (1 - self.beta_1) * layer.dweights

        layer.bias_momentums = self.beta_1 * layer.bias_momentums + (1 - self.beta_1) * layer.dbiases

        # Momentum Bias Correction
        weight_momentums_corrected = layer.weight_momentums / (1 - self.beta_1 ** (self.iterations + 1))

        bias_momentums_corrected = layer.bias_momentums / (1 - self.beta_1 ** (self.iterations + 1))

        # Update cache
        layer.weight_cache = self.beta_2 * layer.weight_cache +  (1 - self.beta_2) * layer.dweights**2

        layer.bias_cache = self.beta_2 * layer.bias_cache +  (1 - self.beta_2) * layer.dbiases**2

        #Cache Bias Correction

        weight_cache_corrected = layer.weight_cache /  (1 - self.beta_2 ** (self.iterations + 1))
        bias_cache_corrected = layer.bias_cache / (1 - self.beta_2 ** (self.iterations + 1))
        
        #Update Weights
        layer.weights += -self.current_learning_rate * weight_momentums_corrected / (np.sqrt(weight_cache_corrected) + self.epsilon)
        layer.biases += -self.current_learning_rate * \
                        bias_momentums_corrected /  (np.sqrt(bias_cache_corrected) + self.epsilon)

    #Call once after 1 epoch
    def post_update_params(self):
        self.iterations +=1

class Loss:  

    def regularization_loss(self): #Reports the Regularization loss from each Layers
        
        regularization_loss = 0

        for layer in self.trainable_layers:
        

            if layer.weight_regularizer_l1 > 0: #L1 Weight Regularization
                regularization_loss += layer.weight_regularizer_l1 * np.sum(np.abs(layer.weights))

            if layer.weight_regularizer_l2 > 0: #L2 Weight Regularization
                        regularization_loss += layer.weight_regularizer_l2 * np.sum((layer.weights)**2)

            if layer.bias_regularizer_l1 > 0: #L1 Bias Regularization
                        regularization_loss += layer.bias_regularizer_l1 * np.sum(np.abs(layer.biases))
            
            if layer.bias_regularizer_l2 > 0: #L2 Bias Regularization
                        regularization_loss += layer.bias_regularizer_l2 * np.sum((layer.biases)**2)
        
        return regularization_loss

    def remember_trainable_layers(self, trainable_layers):
         self.trainable_layers = trainable_layers

    
    def calculate(self, output, true_class, *, include_regularization=False): #Calculate data and regularization losses; output = Softmax Probabilities;
                                                                              #calculate() is called once per batch
        sample_loss = self.forward(output,true_class)    #Calls forward function in class Loss_CategoricalCrossentropy(Loss)

        #calculate mean loss
        data_loss = np.mean(sample_loss)    #Average loss for each batch of sample

        self.accumulated_sum += np.sum(sample_loss) #Total Loss for all samples
        self.accumulated_count += len(sample_loss)

        if not include_regularization:
             return data_loss

        return data_loss, self.regularization_loss()

    def calculate_accumulated(self, *, include_regularization=False):  
         data_loss = self.accumulated_sum / self.accumulated_count   #Average Loss of all Samples

         if not include_regularization:
              return data_loss

         return data_loss, self.regularization_loss()

    def new_pass(self):   #Resets at the start of every Epoch
         self.accumulated_sum = 0
         self.accumulated_count = 0

class Loss_CategoricalCrossentropy(Loss):

    def forward(self, output, true_class):  
        samples = len(output)

        #Clip data to prevent division by 0
        output_clipped = np.clip(output, 1e-7, 1-1e-7)

        #If Categorical Labels
        if len(true_class.shape) == 1:
            correct_confidences = output_clipped[range(samples), true_class]

        #If One-hot encoded labels
        elif len(true_class.shape) == 2:
            correct_confidences = np.sum(output_clipped * true_class, axis=1)

        loss = -np.log(correct_confidences)
        return loss

    def backward(self, dvalues, true_class):
        samples = len(dvalues)

        labels = len(dvalues[0]) # number of classes (columns) per row

        if len(true_class.shape) == 1:
            true_class = np.eye(labels)[true_class]  #Creates indentity matrix according to the true_class position

        self.dinputs = -true_class/ dvalues     #Calculate gradients of the correct class according to derivatives of -log(dvalues) -> -1/dvalues
        self.dinputs = self.dinputs / samples   #Averages the Gradients over the batch loss

#Wraps Softmax activation and cross-entropy Loss
class Activation_Softmax_Loss_CategoricalCrossentropy():

    def backward(self, dvalues, true_class):  #Shortcut to calculate Gradient
        samples = len(dvalues)

        if len(true_class.shape) == 2:
            true_class = np.argmax(true_class, axis=1)

        self.dinputs = dvalues.copy()

        self.dinputs[range(samples), true_class] -=1

        self.dinputs = self.dinputs / samples


class Loss_BinaryCrossentropy(Loss):

     def forward(self, output, true_class):

          output_clipped = np.clip(output, 1e-7, 1-1e-7)

          # Calculate sample-wise loss
          sample_losses = -(true_class * np.log(output_clipped) + (1 - true_class) * np.log(1 - output_clipped))  #Y is either 0(False) or 1(True)
                            
          sample_losses = np.mean(sample_losses, axis=-1)
          # Return losses
          return sample_losses

     def backward(self, dvalues, true_class):
        samples = len(dvalues)

        #Use the first sample to count them
        outputs = len(dvalues[0])
            
        clipped_dvalues = np.clip(dvalues, 1e-7, 1 - 1e-7)

        self.dinputs = -(true_class / clipped_dvalues - (1 - true_class) / (1 - clipped_dvalues)) / outputs

        self.dinputs = self.dinputs / samples

class Loss_MeanSquaredError(Loss): #Measures how far off the prediction to the True Class
     def forward(self, output, true_class):
          sample_losses = np.mean((true_class - output)**2, axis=-1)

          return sample_losses
     
     def backward(self, dvalues, true_class):
          samples = len(dvalues)
          outputs = len(dvalues[0])

          self.dinputs = -2 * (true_class - dvalues) / outputs

          self.dinputs = self.dinputs / samples


class Accuracy:

     #Calculates accuracy
     def calculate(self, predictions, y):
          #Get comparison results
          comparisons = self.compare(predictions, y)
          accuracy = np.mean(comparisons)

          self.accumulated_sum += np.sum(comparisons)
          self.accumulated_count += len(comparisons)

          return accuracy

     def calculate_accumulated(self):

          accuracy = self.accumulated_sum / self.accumulated_count

          return accuracy

     def new_pass(self):
          self.accumulated_sum = 0
          self.accumulated_count = 0
     

# Accuracy calculation for classification model
class Accuracy_Categorical(Accuracy):

     def init(self, y): 
          pass

     def compare(self, predictions, y):
          if len(y.shape) == 2:
               y = np.argmax(y, axis=1)
          return predictions == y

# Accuracy calculation for regression model
class Accuracy_Regression(Accuracy):
     def __init__(self):
          # Create precision property
          self.precision = None

     # Calculates precision value based on passed in ground truth values
     def init(self, y, reinit=False):
          if self.precision is None or reinit:
               self.precision = np.std(y) / 250

     # Compares predictions to the ground truth values
     def compare(self, predictions, y):
          
          return np.absolute(predictions - y) < self.precision


class Model:

     def __init__(self):  # __init__ creates an empty Model
          self.layers = [] #We are putting all the layers in the list to loop

          self.softmax_classifier_output = None   #Initializing the Model to hold object "Activation_Softmax_Loss_CategoricalCrossentropy()";"None" means not using it now

     def add(self,layer):
          self.layers.append(layer)

     def set(self, * , loss=None, optimizer=None, accuracy=None): #These are not keyword arguments, not layers; Do not have default values
          if loss is not None:   
               self.loss = loss

          if optimizer is not None:
               self.optimizer = optimizer

          if accuracy is not None:
               self.accuracy = accuracy

     def finalize(self):

          self.input_layer = Layer_Input()

          layer_count = len(self.layers) #Count objects in the list

          #Initialize a list containing trainable layers:
          self.trainable_layers = []

          for i in range(layer_count):   ###Need more detailed explaination

               if i == 0: #First layer
                    self.layers[i].prev = self.input_layer  #Previous Layer of Dense 1 is Input Layer to keep the Loop running
                    self.layers[i].next = self.layers[i+1]

               elif i < layer_count - 1:                    #Checks whether the current layer is before the last layer
                    self.layers[i].prev = self.layers[i-1]
                    self.layers[i].next = self.layers[i+1]

               else:
                    self.layers[i].prev = self.layers[i-1]
                    self.layers[i].next = self.loss         #Loss Function configured from "model.set"; Connecting Softmax(Last Layer) to the Categorical Cross-Entropy loss object.
                    self.output_layer_activation = self.layers[i] #self.layers[i] = Activation_Softmax()

               if hasattr(self.layers[i], 'weights'):  #Add the Layers containing "weights" attributes into trainable layers
                    self.trainable_layers.append(self.layers[i])

               if self.loss is not None:
                    self.loss.remember_trainable_layers(self.trainable_layers)

          if isinstance(self.layers[-1], Activation_Softmax) and isinstance(self.loss, Loss_CategoricalCrossentropy): # Checks whether the model uses Categorical Cross-Entropy as its loss function.
                                                                                                                      # Checks whether the last layer is Activation_Softmax()
               self.softmax_classifier_output = Activation_Softmax_Loss_CategoricalCrossentropy()

     #Train the Model
     def train(self, X, y, *, epochs=1, batch_size = None, print_every=1, validation_data=None):  #X,y are training images and correct labels
          
          self.accuracy.init(y) 

          train_steps = 1

          # Calculate number of steps
          if batch_size is not None:   #Training Data
               train_steps = len(X) // batch_size

               if train_steps * batch_size < len(X):
                    train_steps += 1

          #Main training loop
          for epoch in range(1, epochs+1):

               print(f'epoch: {epoch}')

               #Reset accumulated values in loss and accuracy objects; Calls loss.new_pass()
               self.loss.new_pass()
               self.accuracy.new_pass()

               for step in range(train_steps):
                    if batch_size is None: #If no batch size is set, train using full dataset in one step
                         batch_X = X
                         batch_y = y

                    else: #Batch slicing
                         batch_X = X[step*batch_size:(step+1)* batch_size]
                         batch_y = y[step*batch_size:(step+1)* batch_size]

                    #Forward Pass
                    output = self.forward(batch_X, training = True) #Calls Model.forward; 128 images per batch go through layers

                    data_loss, regularization_loss = self.loss.calculate(output, batch_y, include_regularization = True) #Calls Loss.calculate; Compares output with Ground Truths
               
                    loss = data_loss + regularization_loss

                    predictions = self.output_layer_activation.predictions(output) #self.output_layer_Activation is Activation_Softmax() from def finalize
                                                                                #."predictions(output)" calls Activation_Softmax.prediction on the outputs
                    accuracy = self.accuracy.calculate(predictions, batch_y)

                    #Backward Pass
                    self.backward(output, batch_y)

                    #Optimize layers
                    self.optimizer.pre_update_params()
                    for layer in self.trainable_layers:
                         self.optimizer.update_params(layer)
                    self.optimizer.post_update_params()

                    #Print summary
                    # Print a summary
                    if not step % print_every or step == train_steps - 1:
                         print(f'step: {step},' +
                              f'acc: {accuracy:.3f}, ' +
                              f'loss: {loss:.3f} (' +
                              f'data_loss: {data_loss:.3f}, ' +
                              f'reg_loss: {regularization_loss:.3f}), ' +
                              f'lr: {self.optimizer.current_learning_rate}')

               epoch_data_loss, epoch_regularization_loss = self.loss.calculate_accumulated(include_regularization = True)

               epoch_loss = epoch_data_loss + epoch_regularization_loss
               epoch_accuracy = self.accuracy.calculate_accumulated()

               print(f'training, ' +
                    f'acc: {epoch_accuracy:.3f}, ' +
                    f'loss: {epoch_loss:.3f} (' +
                    f'data_loss: {epoch_data_loss:.3f}, ' +
                    f'reg_loss: {epoch_regularization_loss:.3f}), ' +
                    f'lr: {self.optimizer.current_learning_rate}')

               #If there is validation data
               if validation_data is not None: #Validation_data = X_val, y_val
                    self.evaluate(*validation_data, batch_size=batch_size)

     def evaluate(self, X_val, y_val, *, batch_size=None):
                    
                    validation_steps = 1

                    if batch_size is not None:
                         validation_steps = len(X_val) // batch_size

                         if validation_steps * batch_size < len(X_val):
                              validation_steps +=1

                    self.loss.new_pass()
                    self.accuracy.new_pass()

                    for step in range(validation_steps):
                         if batch_size is None:
                              batch_X = X_val
                              batch_y = y_val

                         else:
                              batch_X = X_val[step*batch_size: (step+1)*batch_size]
                              batch_y = y_val[step*batch_size:(step+1)*batch_size]



                         output = self.forward(batch_X, training=False)  #Turns Dropout off to use all neurons

                         self.loss.calculate(output, batch_y)

                         predictions = self.output_layer_activation.predictions(output)

                         self.accuracy.calculate(predictions, batch_y)

                    validation_loss = self.loss.calculate_accumulated()
                    validation_accuracy = self.accuracy.calculate_accumulated()

                    # Print a summary
                    print(f'validation, ' +
                         f'acc: {validation_accuracy:.3f}, ' +
                         f'loss: {validation_loss:.3f}')

     def predict(self, X, *, batch_size=None):
          prediction_steps = 1

          if batch_size is not None:
               prediction_steps = len(X) // batch_size

               if prediction_steps * batch_size < len(X):
                    prediction_steps +=1

          output = []

          for step in range(prediction_steps):
            
            if batch_size is None:
                batch_X = X

            # Otherwise slice a batch
            else:
                batch_X = X[step*batch_size:(step+1)*batch_size]

            # Perform the forward pass
            batch_output = self.forward(batch_X, training=False)

            # Append batch prediction to the list of predictions
            output.append(batch_output)

          # Stack and return results
          return np.vstack(output)

     def forward(self, X, training): #Sends 3000 samples through layers
          self.input_layer.forward(X, training)

          for layer in self.layers:
               layer.forward(layer.prev.output, training)

          return layer.output

     #Backward pass
     def backward(self, output, y):
          if self.softmax_classifier_output is not None:
               self.softmax_classifier_output.backward(output, y)

               self.layers[-1].dinputs = self.softmax_classifier_output.dinputs

               for layer in reversed(self.layers[:-1]):
                    layer.backward(layer.next.dinputs)

               return

          self.loss.backward(output, y)

          for layer in reversed(self.layers):
               layer.backward(layer.next.dinputs)

     def get_parameters(self):

        # Create a list for parameters
        parameters = []

        # Iterable trainable layers and get their parameters
        for layer in self.trainable_layers:
            parameters.append(layer.get_parameters())

        # Return a list
        return parameters


     # Updates the model with new parameters
     def set_parameters(self, parameters):
        # Iterate over the parameters and layers
        # and update each layers with each set of the parameters
        for parameter_set, layer in zip(parameters,
                                        self.trainable_layers):
            layer.set_parameters(*parameter_set)

     # Saves the parameters to a file
     def save_parameters(self, path):

          # Open a file in the binary-write mode
          # and save parameters into it
          with open(path, 'wb') as f:
               pickle.dump(self.get_parameters(), f)

     # Loads the weights and updates a model instance with them
     def load_parameters(self, path):

          # Open file in the binary-read mode,
          # load weights and update trainable layers
          with open(path, 'rb') as f:
               self.set_parameters(pickle.load(f))

     # Saves the model
     def save(self, path):

          # Make a deep copy of current model instance
          model = copy.deepcopy(self)

          # Reset accumulated values in loss and accuracy objects
          model.loss.new_pass()
          model.accuracy.new_pass()

          # Remove data from the input layer
          # and gradients from the loss object
          model.input_layer.__dict__.pop('output', None)
          model.loss.__dict__.pop('dinputs', None)

          # For each layer remove inputs, output and dinputs properties
          for layer in model.layers:
               for property in ['inputs', 'output', 'dinputs', 'dweights', 'dbiases']:
                    layer.__dict__.pop(property, None)

          # Open a file in the binary-write mode and save the model
          with open(path, 'wb') as f:
               pickle.dump(model, f)


     # Loads and returns a model
     @staticmethod
     def load(path):

          # Open file in the binary-read mode, load a model
          with open(path, 'rb') as f:
               model = pickle.load(f)

          # Return a model
          return model


def load_mnist_dataset(dataset, path):
     labels = os.listdir(os.path.join(path, dataset))

     X = []
     y = []

     for label in labels:
          for file in os.listdir(os.path.join(path, dataset, label)):
               image = cv2.imread( os.path.join(path, dataset, label, file), cv2.IMREAD_UNCHANGED)

               X.append(image)
               y.append(label)

     return np.array(X), np.array(y).astype('uint8')

def create_data_mnist(path):
     
     X,y = load_mnist_dataset('train', path)
     X_test, y_test = load_mnist_dataset('test', path)

     return X, y, X_test, y_test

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
         gray28 = 255 - gray28            # Same inversion as the original pants.png code       

    # Flatten to one row of 784 values and scale to the range -1 to 1 to fit the layers
    image_data = (gray28.reshape(1, -1).astype(np.float32) - 127.5) / 127.5

    # Same steps as the original script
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
        gr.Image(label='What the model sees (28x28 grayscale)', type='pil'),
    ],
    title='Image Classifier',
    description=('Upload a picture of a single clothing item. It is converted to grayscale, ')
)

if __name__ == '__main__':
    application.launch()