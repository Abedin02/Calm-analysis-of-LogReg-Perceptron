from utils import load_linearly_separable_large_margin_dataset, load_linearly_separable_small_margin_dataset
from perceptron import Perceptron
from logistic_regression import LogisticRegression
import numpy as np


def test_perceptron_train():

	"""
	tests perceptron train

	"""

	print('----------------------')
	print('Test Perceptron Train')
	print('----------------------')

	# train logistic regression train
	X_small, y_small = load_linearly_separable_small_margin_dataset()
	X_large, y_large = load_linearly_separable_large_margin_dataset()
	perceptron = Perceptron()


	test_cases = [
		[X_small, y_small, [-13.162,9.264], 8],
		[X_large, y_large, [-6.326,7.083], 0],
	]

	for test_number, (X, y, w, b) in enumerate(test_cases, start=1):
		perceptron.train(X, y)
		w_pred, b_pred = np.round(perceptron.w, 3).tolist(), np.round(perceptron.b, 3)

		if w_pred != w or b_pred != b:
			print(f'Case {test_number}: FAILED')
			print(f'Expected {w, b} but got {w_pred, b_pred}')
		else:
			print(f'Case {test_number}: passed')

	print()


def test_perceptron_predict():

	"""
	tests perceptron train

	"""

	print('-----------------------')
	print('Test Perceptron Predict')
	print('-----------------------')

	# train logistic regression train
	X_small, y_small = load_linearly_separable_small_margin_dataset()
	X_large, y_large = load_linearly_separable_large_margin_dataset()
	perceptron = Perceptron()


	test_cases = [
		[X_small, y_small, [1, -1, 1, 1, -1]],
		[X_large, y_large, [1, -1, -1, 1, 1]],
	]

	for test_number, (X, y, y_predicted) in enumerate(test_cases, start=1):
		perceptron.train(X, y)
		y_pred = perceptron.predict(X)[:5].tolist()
		
		if y_pred != y_predicted:
			print(f'Case {test_number}: FAILED')
			print(f'Expected {y_predicted} but got {y_pred}')
		else:
			print(f'Case {test_number}: passed')

	print()


def test_sigmoid():

	"""
	test sigmoid 

	"""

	print('------------')
	print('Test Sigmoid')
	print('--------------')


	test_cases = [
		[1, .731],
		[5, .993],
		[-.3, .426]
	]

	log_reg = LogisticRegression()

	for test_number, (x, y) in enumerate(test_cases, start=1):

		pred = np.round(log_reg.sigmoid(x), 3)

		if pred != y:
			print(f'Case {test_number}: FAILED')
			print(f'Expected {y} but got {pred}')
		else:
			print(f'Case {test_number}: passed')

	print()


def test_log_loss():

	"""
	test sigmoid 

	"""

	print('-------------')
	print('Test log loss')
	print('---------------')


	test_cases = [
		[1, .8, .223],
		[1, .2, 1.609], 
		[0, .1, .105],
		[0, 0.2, .223],
	]

	log_reg = LogisticRegression()

	for test_number, (y, y_pred, expected) in enumerate(test_cases, start=1):

		pred = np.round(log_reg.log_loss(y, y_pred), 3)

		if pred != expected:
			print(f'Case {test_number}: FAILED')
			print(f'Expected {pred} but got {expected}')
		else:
			print(f'Case {test_number}: passed')
		

	print()


def test_logistic_regression_train():

	'''
	test logistic regression train

	'''

	print('-----------------------------')
	print('Test Logistic Regression Train')
	print('------------------------------')

	# train logistic regression train
	X_small, y_small = load_linearly_separable_small_margin_dataset()
	log_reg = LogisticRegression()

	test_cases = [
		[X_small, y_small, [-7.145, 0.481], -0.445],
	]

	for test_number, (X, y, w, b) in enumerate(test_cases, start=1):
		log_reg.train(X, y)
		w_pred, b_pred = np.round(log_reg.w, 3).tolist(), np.round(log_reg.b, 3)

		if w_pred != w or b_pred != b:
			print(f'Case {test_number}: FAILED')
			print(f'Expected {w, b} but got {w_pred, b_pred}')
		else:
			print(f'Case {test_number}: passed')
	

	print()


def test_logistic_regression_predict():

	"""
	test logistic regression predict

	"""

	print('--------------------------------')
	print('Test Logistic Regression Predict')
	print('--------------------------------')

	# train logistic regression train
	X_small, y_small = load_linearly_separable_small_margin_dataset()
	log_reg = LogisticRegression()


	test_cases = [
		[X_small, y_small, [1,1,1,1,1], 0],
		[X_small, y_small, [0,0,0,1,0], .1],
		[X_small, y_small, [0,0,0,0,0], .9],
	]

	for test_number, (X, y, y_predicted, threshold) in enumerate(test_cases, start=1):
		log_reg.train(X, y)
		y_pred = log_reg.predict(X,threshold)[:5].astype(int).tolist()
		
		if y_pred != y_predicted:
			print(f'Case {test_number}: FAILED')
			print(f'Expected {y_predicted} but got {y_pred}')
		else:
			print(f'Case {test_number}: passed')
	

	print()


def run_tests():

	"""
	runs all tests

	"""

	print('')
	print('#############')
	print('Run All Tests')
	print('#############')
	print('')

	test_perceptron_train()
	test_perceptron_predict()
	test_sigmoid()
	test_log_loss()
	test_logistic_regression_train()
	test_logistic_regression_predict()


if __name__ == '__main__':

	run_tests()




