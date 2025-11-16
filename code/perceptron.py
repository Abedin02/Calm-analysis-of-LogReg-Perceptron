import numpy as np

class Perceptron:

	"""
	Object to represent a perceptron model

	"""

	def __init__(self, max_iters=1000):

		"""
		Constructor called when object is initialized.

		"""


		# max_iters is the maximum number of passes that 
		# are allowed through the entire training dataset
		self.max_iters = max_iters

		# parameters
		self.w = None
		self.b = None

		# stores number of iterations training took to converge
		self.num_iterations = None



	def train(self, X, y):

		"""
		Trains perceptron model. 

		1) Initialize w to a numpy array of zeros with d elements, and initialize b to a scalar value of 0
		2) Iterate self.max_iters times, and for each iteration, iterate through each example in the training set
		3) For each sample, compute the pre-activation value z = wx + b. If the prediction based on the pre-activation
		   would be incorrect (e.g y_pred * z <= 0) then update the weights and bias. (e.g. w = w + yx and b = b + y)
		4) If for any iteration all the training examples are predicted correctly, then break from the outer loop
		   to complete the training
		5) Store w, b, and the number of iterations it took to train as class attributes

		Args:
			X (np array): n x d array of training data
			y (np array): array of training labels

	
		"""

		# initilaize w to a numpy array of zeros with d elements 
		w = np.zeros(X.shape[1])
		b = 0
		num_iterations = 0
		while num_iterations < self.max_iters:
			all_correct = True
			num_iterations += 1
			z = 0
			for i in range(X.shape[0]):
				z = np.dot(w, X[i]) + b
				if y[i] * z <= 0:
					w = w + y[i] * X[i]
					b = b + y[i]
					all_correct = False
			if all_correct:
				break

		# store w and b and number of iterations it took to converge
		self.w = w
		self.b = b
		self.num_iterations = num_iterations

		

	def predict(self, X):

		"""
		Computes predictions for multiple instances using perceptron. 

		1) Compute z = wx + b for each example
		2) If the pre-activation (z) is >= 0 than predict the 1 class. If the pre-activation is < 0 then predict the -1 class.

		Args:
			X (2D numpy array): A numpy array of size (n x d) where each row is a training instance

		Returns:
			y_pred: 1d array of predicted labels

		"""

		
		y_pred = np.zeros(len(X))
		z = np.dot(X, self.w) + self.b
		for i in range(len(X)):
			if z[i] >= 0:
				y_pred[i] = 1
			else:
				y_pred[i] = -1

		return y_pred

	
	def name(self):

		"""
		Name of model
	
		"""

		return 'Perceptron'

