import numpy as np
import nnfs
from nnfs.datasets import sine_data, spiral_data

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

    def forward(self, inputs, training): ###What is training?
        self.inputs = inputs  

        #If not in the training mode, then return values
        if not training:
             self.output = inputs.copy()
             return

        #Create and scale mask
        self.binary_mask = np.random.binomial(1, self.rate, size=inputs.shape) / self.rate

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
            jacobian_matrix = np.diagflat(single_output) - \
            np.dot(single_output, single_output.T)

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

    
    def calculate(self, output, true_class, *, include_regularization=False): #Output = Softmax Probs;

        sample_loss = self.forward(output,true_class)    #Calls forward function in class Loss_CategoricalCrossentropy(Loss)

        #calculate mean loss
        data_loss = np.mean(sample_loss) #Averages the loss over 3000 samples

        if not include_regularization:
             return data_loss

        return data_loss, self.regularization_loss()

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

          return accuracy

# Accuracy calculation for classification model
class Accuracy_Categorical(Accuracy):

     def init(self, y): #No accuracy needed; Meaning???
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

     def set(self, * , loss, optimizer, accuracy): #These are not keyword arguments, not layers; Do not have default values
          self.loss = loss
          self.optimizer = optimizer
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

               self.loss.remember_trainable_layers(self.trainable_layers)

          if isinstance(self.layers[-1], Activation_Softmax) and isinstance(self.loss, Loss_CategoricalCrossentropy): # Checks whether the model uses Categorical Cross-Entropy as its loss function.
                                                                                                                      # Checks whether the last layer is Activation_Softmax()
               self.softmax_classifier_output = Activation_Softmax_Loss_CategoricalCrossentropy()

     #Train the Model
     def train(self, X, y, *, epochs=1, print_every=1, validation_data=None):  #X,y are training inputs and correct labels
          self.accuracy.init(y) 

          #Main training loop
          for epoch in range(1, epochs+1):
               #Forward Pass
               output = self.forward(X, training = True) #Calls Model.forward; training=True turns on Dropout

               data_loss, regularization_loss = self.loss.calculate(output, y, include_regularization = True) #Calls Loss.calculate
              
               loss = data_loss + regularization_loss

               predictions = self.output_layer_activation.predictions(output) #self.output_layer_Activation is Activation_Softmax() from def finalize
                                                                              #."predictions(output)" calls Activation_Softmax.prediction on the outputs
               accuracy = self.accuracy.calculate(predictions, y)

               #Backward Pass
               self.backward(output, y)

               #Optimize layers
               self.optimizer.pre_update_params()
               for layer in self.trainable_layers:
                    self.optimizer.update_params(layer)
               self.optimizer.post_update_params()

               #Print summary
               # Print a summary
               if not epoch % print_every:
                    print(f'epoch: {epoch}, ' +
                    f'acc: {accuracy:.3f}, ' +
                    f'loss: {loss:.3f} (' +
                    f'data_loss: {data_loss:.3f}, ' +
                    f'reg_loss: {regularization_loss:.3f}), ' +
                    f'lr: {self.optimizer.current_learning_rate}')

          #If there is validation data
          if validation_data is not None: #Validation_data = X_val, y_val

               X_val, y_val = validation_data

               output = self.forward(X_val, training=False)  #Turns Dropout off to use all neurons

               loss = self.loss.calculate(output, y_val)  #Calculate is called without "Include_Regularization=True", hence return only data loss

               predictions = self.output_layer_activation.predictions(output)

               accuracy = self.accuracy.calculate(predictions, y_val)

               # Print a summary
               print(f'validation, ' +
                    f'acc: {accuracy:.3f}, ' +
                    f'loss: {loss:.3f}')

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

#Dataset
X, y = spiral_data(samples=1000, classes=3)
X_test, y_test = spiral_data(samples=100, classes=3)

model = Model()

model.add(Layer_Dense(2, 512, weight_regularizer_l2= 5e-4, bias_regularizer_l2=5e-4))
model.add(Activation_Relu())
model.add(Layer_Dropout(0.1))
model.add(Layer_Dense(512,3))
model.add(Activation_Softmax())

model.set( loss=Loss_CategoricalCrossentropy(),
          optimizer=Optimizer_Adam(learning_rate=0.05, decay=5e-5),
          accuracy=Accuracy_Categorical())

model.finalize()

model.train(X,y, validation_data=(X_test, y_test), epochs=10000, print_every=100)



 