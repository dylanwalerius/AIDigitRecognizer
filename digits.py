import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def forward(x):
    # layer 1
    # z1 represents activation value before sigmoid, and is gotten by matrix multipliaction with x (the pixel values) and the weights, and then adding the biases
    z1 = x @ W1 + b1
    a1 = sigmoid(z1)

    #layer 2
    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)

    #layer 3
    z3 = a2 @ W3 + b3
    a3 = sigmoid(z3)

    return a3

# loads images from the data set into x, and the correct answers in to y
X, y = fetch_openml("mnist_784", version=1, as_frame=False, return_X_y=True)

X = X / 255.0 # pixels 0-255 become 0-1
y = y.astype(int) # correct answers load as text so this converts to an int

# images are stored with row 0 corresponding to 784 pixel values of each pixels brightness
X_train, y_train = X[:60000], y[:60000] # use images 0-60000 to train
X_test, y_test = X[60000:], y[60000:] # use images 60000-70000 to test

rng = np.random.default_rng(0)

# first layer of neurons. w1 is a matrix of 784 rows and 16 columns. the rows represent the weights and 16 represents the number of neurons in the layer
# dividing by the square root keeps numbers meaningful for the sigmoid function
W1 = rng.standard_normal((784, 16)) / np.sqrt(784)
b1 = np.zeros(16) # biases initialized at 0

# second layer of neurons, takes 16 weights from each of the previous neurons with 16 neurons of its own
W2 = rng.standard_normal((16, 16)) / np.sqrt(16)
b2 = np.zeros(16)

# output layer of neurons, for digits 0-9
W3 = rng.standard_normal((16, 10)) / np.sqrt(16)
b3 = np.zeros(10)

out = forward(X_test)

# takes the largest value in the 10 output neurons as its guess
guesses = np.argmax(out, axis = 1)
print(guesses[:10])
print(np.mean(guesses == y_test))

print(X_train.shape, y_train.shape)

# takes the training data from picture 1 (0), reshapes it into a 28x28 grid, and draws it an an image on a gray colormap
plt.imshow(X_train[0].reshape(28, 28), cmap="gray") 
plt.title(y_train[0])

# actually shows the image
plt.show()