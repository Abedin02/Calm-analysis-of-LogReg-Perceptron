from os.path import join, dirname, abspath, exists
from os import mkdir
from perceptron import Perceptron
from logistic_regression import LogisticRegression
from utils import load_linearly_separable_small_margin_dataset, load_linearly_separable_large_margin_dataset, \
					plot_decision_boundary, accuracy_score, load_non_linear_dataset, load_log_reg_dataset, \
					load_roc_dataset
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# directory where plots are saved do not modify
plots_directory = join(dirname(abspath(__file__)), '..', 'plots')
if not exists(plots_directory):
	mkdir(plots_directory)


def part1(max_iters=1000):

	"""
	In this problem we will explore the effect of the margin on the convergence of the 
	perceptron training algorithm. Follow the instructions below.

	- Train three perceptron models on the three separate datasets that are provided for you. 
	  Two datasets are linearly separable, one having a larger margin than the other. 
	  The third dataset is not linearly separable. 
	- Use the default value for the hyperparameter max_iters of 1000.
	- For each model, we will create a figure of the decision boundary overlayed on the dataset using the plot_decision_boundary 
	  function provided in utils.py.
	- For each model, print to the console both the accuracy achieved on the training dataset, as well as the number of iterations 
	  that was needed to converge. By using the accuracy_score function provided for you in utils.py.

  
	"""

	# load datasets
	X_small_margin, y_small_margin = load_linearly_separable_small_margin_dataset()
	X_large_margin, y_large_margin = load_linearly_separable_large_margin_dataset()
	X_non_linear, y_non_linear= load_non_linear_dataset()

	# values to be printed
	small_margin_acc, large_margin_acc, non_linear_acc = 0, 0, 0
	small_margin_iters, large_margin_iters, non_linear_iters = 0, 0, 0

	# instantiate figures
	fig_small_margin, fig_large_margin, fig_non_linear = plt.figure(), plt.figure(), plt.figure()



	#create perceptron models, train them, get accuracies and iterations, and plot decision boundaries
	Perceptron1 = Perceptron(max_iters=max_iters)
	Perceptron1.train(X_small_margin, y_small_margin)
	small_margin_acc = accuracy_score(y_small_margin, Perceptron1.predict(X_small_margin))
	small_margin_iters = Perceptron1.num_iterations
	fig_small_margin = plot_decision_boundary(X_small_margin, y_small_margin, Perceptron1, "fig_small_margin")

	Perceptron2 = Perceptron(max_iters=max_iters)
	Perceptron2.train(X_large_margin, y_large_margin)
	large_margin_acc = accuracy_score(y_large_margin, Perceptron2.predict(X_large_margin))
	large_margin_iters = Perceptron2.num_iterations
	fig_large_margin = plot_decision_boundary(X_large_margin, y_large_margin, Perceptron2, "fig_large_margin")

	Perceptron3 = Perceptron(max_iters=max_iters)
	Perceptron3.train(X_non_linear, y_non_linear)
	non_linear_acc = accuracy_score(y_non_linear, Perceptron3.predict(X_non_linear))
	non_linear_iters = Perceptron3.num_iterations
	fig_non_linear = plot_decision_boundary(X_non_linear, y_non_linear, Perceptron3, "fig_non_linear")



	
	# save figures
	fig_small_margin.savefig(join(plots_directory, 'part1_small_margin.png'))
	fig_large_margin.savefig(join(plots_directory, 'part1_large_margin.png'))
	fig_non_linear.savefig(join(plots_directory, 'part1_non_linear.png'))

	# print accuracy and iterations
	print(f'Part 1 - Linearly Separable Small Margin Accuracy: {np.round(small_margin_acc, 3)}')
	print(f'Part 1 - Linearly Separable Small Margin Iterations: {small_margin_iters}')
	print(f'Part 1 - Linearly Separable Large Margin Accuracy: {np.round(large_margin_acc, 3)}')
	print(f'Part 1 - Linearly Separable Large Margin Iterations: {large_margin_iters}')
	print(f'Part 1 - Non Linear Dataset Accuracy: {np.round(non_linear_acc, 3)}')
	print(f'Part 1 - Non Linear Dataset Iterations: {non_linear_iters}')


def part2(alphas=[.00001, .01, 1], max_iters=1000):

	"""
	In this problem we will explore the effects of the learning rate on the convergence of
	the logistic regression training algorithm. 
	Following the instructions below:
	- Train three logistic regression models, all on the provided log reg dataset. 
	  For each model use different learning rate values: .00001, .01, 1. Use the default 
	  value for the hyperparemeter max_iters of 1000.
	- For each model, create a figure for the decision boundary overlayed on the dataset 
	  using the plot_decision_boundary function provided in utils.py.
	- For each model, create a loss curve figure in which we will plot the training loss for each epoch. 
	  The y-axis should be the loss and the x-axis should be the epoch (iteration) number.
	- For each model, print to the console the loss on the training dataset, 
	  the number of epochs (iterations) needed to converge, and the accuracy on the training dataset.

	"""

	# load datasets
	X, y = load_log_reg_dataset()

	# values to be printed
	small_margin_acc, large_margin_acc, non_linear_acc = 0, 0, 0
	small_margin_iters, large_margin_iters, non_linear_iters = 0, 0, 0
	acc_a, acc_b, acc_c = 0, 0, 0
	n_iters_a, n_iters_b, n_iters_c = 0, 0, 0
	loss_a, loss_b, loss_c = 0, 0, 0

	# instantiate figures
	fig_loss_curve_a, fig_loss_curve_b, fig_loss_curve_c = plt.figure(), plt.figure(), plt.figure()
	fig_decision_boundary_a, fig_decision_boundary_b, fig_decision_boundary_c = plt.figure(), plt.figure(), plt.figure()



	

	LogReg1 = LogisticRegression(alpha=alphas[0], max_iters=max_iters)
	LogReg1.train(X, y)
	loss_a = LogReg1.training_loss_per_epoch[-1]
	n_iters_a = len(LogReg1.training_loss_per_epoch)
	acc_a = accuracy_score(y, LogReg1.predict(X))
	fig_loss_curve_a = plt.figure()
	plt.plot(range(1, n_iters_a + 1), LogReg1.training_loss_per_epoch, marker='o')
	plt.title(f'Loss Curve (alpha={alphas[0]})')
	plt.xlabel('Epoch')
	plt.ylabel('Loss')
	fig_decision_boundary_a = plot_decision_boundary(X, y, LogReg1, f'Decision Boundary (alpha={alphas[0]})')

	LogReg2 = LogisticRegression(alpha=alphas[1], max_iters=max_iters)
	LogReg2.train(X, y)
	loss_b = LogReg2.training_loss_per_epoch[-1]
	n_iters_b = len(LogReg2.training_loss_per_epoch)
	acc_b = accuracy_score(y, LogReg2.predict(X))
	fig_loss_curve_b = plt.figure()
	plt.plot(range(1, n_iters_b + 1), LogReg2.training_loss_per_epoch, marker='o')
	plt.title(f'Loss Curve (alpha={alphas[1]})')
	plt.xlabel('Epoch')
	plt.ylabel('Loss')
	fig_decision_boundary_b = plot_decision_boundary(X, y, LogReg2, f'Decision Boundary (alpha={alphas[1]})')

	LogReg3 = LogisticRegression(alpha=alphas[2], max_iters=max_iters)
	LogReg3.train(X, y)
	loss_c = LogReg3.training_loss_per_epoch[-1]
	n_iters_c = len(LogReg3.training_loss_per_epoch)
	acc_c = accuracy_score(y, LogReg3.predict(X))
	fig_loss_curve_c = plt.figure()
	plt.plot(range(1, n_iters_c + 1), LogReg3.training_loss_per_epoch, marker='o')
	plt.title(f'Loss Curve (alpha={alphas[2]})')
	plt.xlabel('Epoch')
	plt.ylabel('Loss')
	fig_decision_boundary_c = plot_decision_boundary(X, y, LogReg3, f'Decision Boundary (alpha={alphas[2]})')




	# save loss curve figures
	fig_loss_curve_a.savefig(join(plots_directory, 'part2_loss_curve_alpha=.00001.png'))
	fig_loss_curve_b.savefig(join(plots_directory, 'part2_loss_curve_alpha=.01.png'))
	fig_loss_curve_c.savefig(join(plots_directory, 'part2_loss_curve_alpha=.1.png'))
	
	# save decision boundary figures
	fig_decision_boundary_a.savefig(join(plots_directory, 'part2_decision_boundary_alpha=.00001.png'))
	fig_decision_boundary_b.savefig(join(plots_directory, 'part2_decision_boundary_alpha=.01.png'))
	fig_decision_boundary_c.savefig(join(plots_directory, 'part2_decision_boundary_alpha=1.png'))

	# print results
	print(f'Part 2 - alpha=.00001 Loss: {np.round(loss_a,3)}')
	print(f'Part 2 - alpha=.00001 # Epochs: {n_iters_a}')
	print(f'Part 2 - alpha=.00001 Training Accuracy: {np.round(acc_a, 3)}')
	print(f'Part 2 - alpha=.01 Loss: {np.round(loss_b, 3)}')
	print(f'Part 2 - alpha=.01 # Epochs: {n_iters_b}')
	print(f'Part 2 - alpha=.01 Training Accuracy: {np.round(acc_b, 3)}')
	print(f'Part 2 - alpha=1 Loss: {np.round(loss_c, 3)}')
	print(f'Part 2 - alpha=1 # Epochs: {n_iters_c}')
	print(f'Part 2 - alpha=1 Training Accuracy: {np.round(acc_c, 3)}')




def part3(alphas=[.01,1], max_iters=1000):

	"""
	This function will generate ROC curves and compute the AUC score.

	- Train two logistic regression models on the roc dataset with the following learning rates: .01, 1. 
	  Use the default value for the hyperparemeter max_iters of 1000.
	- For each model compute the true positive rate and false positive rate on the training set for 100
	  thresholds, evenly spaced between 0 and 1, inclusive.
	- For each model, create an ROC figure as a line plot with false positive rate on the x-axis
	  and true positive rate on the y-axis.
	- For each model, compute and print to the console the AUC score using a trapezoidal sum

	"""

	# load dataset
	X, y = load_roc_dataset()

	# values to be printed
	auc_small_alpha, auc_large_alpha= 0, 0

	# instantiate figures
	fig_roc_curve_a, fig_roc_curve_b = plt.figure(), plt.figure()

	# Creating the ROC curves and calculating AUCs
	LogReg_small_alpha = LogisticRegression(alpha=alphas[0], max_iters=max_iters)
	LogReg_small_alpha.train(X, y)
	thresholds = np.linspace(0, 1, 100)
	tpr_a = []
	fpr_a = []
	for thresh in thresholds:
		y_pred = LogReg_small_alpha.predict(X, thresh)
		tp = np.sum((y_pred == 1) & (y == 1))
		fp = np.sum((y_pred == 1) & (y == 0))
		tpr = tp / np.sum(y == 1)
		fpr = fp / np.sum(y == 0)
		tpr_a.append(tpr)
		fpr_a.append(fpr)

	auc_small_alpha = np.trapz(tpr_a, fpr_a)
	fig_roc_curve_a = plt.figure()
	plt.plot(fpr_a, tpr_a, marker='o')
	plt.title(f'ROC Curve (alpha={alphas[0]})')
	plt.xlabel('False Positive Rate')
	plt.ylabel('True Positive Rate')


	LogReg_large_alpha = LogisticRegression(alpha=alphas[1], max_iters=max_iters)
	LogReg_large_alpha.train(X, y)
	probs_b = LogReg_large_alpha.sigmoid(X)
	thresholds = np.linspace(0, 1, 100)
	tpr_b = []
	fpr_b = []
	for thresh in thresholds:
		y_pred = LogReg_large_alpha.predict(X, thresh)
		tp = np.sum((y_pred == 1) & (y == 1))
		fp = np.sum((y_pred == 1) & (y == 0))
		tpr = tp / np.sum(y == 1)
		fpr = fp / np.sum(y == 0)
		tpr_b.append(tpr)
		fpr_b.append(fpr)

	auc_large_alpha = np.trapz(tpr_b, fpr_b)
	fig_roc_curve_b = plt.figure()
	plt.plot(fpr_b, tpr_b, marker='o')
	plt.title(f'ROC Curve (alpha={alphas[1]})')
	plt.xlabel('False Positive Rate')
	plt.ylabel('True Positive Rate')

	# save figures
	fig_roc_curve_a.savefig(join(plots_directory, f'part3_roc_curve_alpha=.01.png'))
	fig_roc_curve_b.savefig(join(plots_directory, f'part3_roc_curve_alpha=1.png'))

	
	# print results
	print(f'Part 3 - alpha=.01 AUC: {np.round(auc_small_alpha,3)}')
	print(f'Part 3 - alpha=.1 AUC: {np.round(auc_large_alpha,3)}')

	

if __name__ == '__main__':

	part1()
	part2()
	part3()


