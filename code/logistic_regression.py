import numpy as np

class LogisticRegression:

	"""
	Object to represent a logistic regression model

	"""

	def __init__(self, max_iters=1000, alpha=.05):

		"""
		Constructor called when object is initialized.

		"""

		# alpha is the learning rate
		# max_iters is the maximum number of passes that 
		# are allowed through the entire training dataset
		self.alpha = alpha
		self.max_iters = max_iters

		# parameters
		self.w = None
		self.b = None

		# stores training loss per each iteration (epoch)
		self.training_loss_per_epoch = []



	def sigmoid(self, x):

		"""
		sigmoid function

		Args:
		x (np array): numpy array

		Returns:
		sig (np array): numpy array of sigmoid function of all values in x

		"""


		

		sig = np.array(0)
		sig = 1 / (1 + np.e ** (-x))
		return sig

	def log_loss(self, y, y_hat, epsilon=1e-16):

		"""
		computes log loss

		Args:
		y (np array): truth
		y_hat (np array): prediction
		epsilon (float): epsilon for numerical stability because argument for log cannot be <= 0

		Returns:
		loss (np array): log loss

		"""
	
	
		# clip y_hat between eps and 1-eps to for numerical stability
		y_hat = np.clip(y_hat, epsilon, 1 - epsilon)


	
		log_loss = 0
		log_loss = -y * np.log(y_hat) - (1 -y) * np.log(1-y_hat)

		return log_loss


	def train(self, X, y):

		"""
		Trains logistic regression using stochastic gradient descent. 

		1) Initialize w to a numpy array of zeros with d elements, and initialize b to a scalar value of 0.
		2) Iterate self.max_iters times and for each iteration, iterate through each example in the training set
		3) For each sample
			- compute the pre-activation value z = wx + b
			- compute the activation as a = sigmoid(z)
			- compute the log loss
			- compute the gradients dL/dw and dL/db as shown in the lecture slides
			- update w and b using the gradient descent update rule
		4) After iterating through all examples in the dataset, compute the predictions for the entire training dataset.
		   and compute the average training loss for the iteration (epoch). If the epoch loss did not decrease, then break from the  
		   outer loop to complete training. If this is the case, also reset the weights and bias to their state
		   from the previous iteration that had a lower loss. Do not save the training loss for this final iteration
		   where the loss increased.
		5) Store w, b, and a list of the average training loss at each iteration.

		Args:
			X (np array): n x d array of training data
			y (np array): array of training labels
			alpha (float): learning rate
			max_iter (int): maximum number of iterations


	 	 """

		# initilaize w, b, and training loss
		
		b = 0
		w = np.zeros(X.shape[1])
	
		
		num_iters = 0
		training_loss = []
		curr_b = 0
		curr_w = np.zeros(X.shape[1])
		while num_iters < self.max_iters:
			preds = np.zeros(len(X))
			log_loss = 0
			for i in range(X.shape[0]):
				z = np.dot(w, X[i]) + b
				a = self.sigmoid(z)
				loss = self.log_loss(y[i], a)
				dL_dw = (a - y[i]) * X[i]
				dL_db = (a - y[i])
				w = w - self.alpha * dL_dw
				b = b - self.alpha * dL_db
				
				
			# compute predictions for entire training dataset
			for j in range(X.shape[0]):
				z = np.dot(w, X[j]) + b
				a = self.sigmoid(z)
				preds[j] = a
			# compute log loss for entire training dataset
			loss = self.log_loss(y, preds)
			
			# compute average training loss for iteration
			training_loss = np.append(training_loss, np.mean(loss))
			
			if num_iters > 1 and training_loss[num_iters] > training_loss[num_iters - 1]:
				b = curr_b
				w = curr_w
				break


			curr_b = b
			curr_w = w
			num_iters += 1



		# store w and b 
		self.w = w
		self.b = b
		self.training_loss_per_epoch = training_loss


	
	def predict(self, X, threshold=.5):

		"""
		Computes predictions for multiple instances using logistic regression. 

		1) Compute the pre activatiom z = wx + b for each example in X
		2) Compute the activation probability a = sigmoid(z)
		3) If activation is greater than or equal to the threshold (use >=), then predict the 1 class. Otherwise predict the 0 class.


		Args:
			X (2D numpy array): A numpy array of size (n x d) where each row is an instance

		Returns:
			y_pred: 1d array of predicted labels

		"""

		y_pred = np.zeros(len(X))
		z = np.dot(X, self.w) + self.b
		a = self.sigmoid(z)
		for i in range(len(X)):
			if a[i] >= threshold:
				y_pred[i] = 1
			else:
				y_pred[i] = 0

		return y_pred

	def name(self):

		"""
		Name of model
	
		"""

		return 'Logistic Regression'


