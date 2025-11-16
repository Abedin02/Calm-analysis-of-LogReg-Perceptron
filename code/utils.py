import numpy as np
import math
import matplotlib.pyplot as plt
from matplotlib import colors
from os.path import join

"""
utility functions

"""

def accuracy_score(y_true, y_pred):

  """
  Calculates the accuracy score beween truth and predictions

  Args:
  y_true (1d np.array): array of truth labels
  y_pred (1d np.array): array of prediction labels

  Returns:
  float: accuracy score

  """


  accuracy = np.mean(y_true == y_pred)

  return accuracy

def load_roc_dataset():

  """
  loads roc dataset

  Returns:
  X (2d  np.array): An array of size (n x d) 
  y (1d np.array): The array of labels of size n

  """

  X_path = join('..', 'datasets', 'X_roc.npy')
  y_path =  join('..', 'datasets', 'y_roc.npy')

  X = np.load(X_path)
  y = np.load(y_path)


  return X, y


def load_linearly_separable_small_margin_dataset():

  """
  loads linearlys separable small margin dataset

  Returns:
  X (2d  np.array): An array of size (n x d) 
  y (1d np.array): The array of labels of size n

  """

  X_path = join('..', 'datasets', 'X_linearly_separable_small_margin.npy')
  y_path =  join('..', 'datasets', 'y_linearly_separable_small_margin.npy')

  X = np.load(X_path)
  y = np.load(y_path)


  return X, y


def load_linearly_separable_large_margin_dataset():

  """
  loads linearlys separable large margin dataset

  Returns:
  X (2d  np.array): An array of size (n x d) 
  y (1d np.array): The array of labels of size n

  """

  X_path = join('..', 'datasets', 'X_linearly_separable_large_margin.npy')
  y_path =  join('..', 'datasets', 'y_linearly_separable_large_margin.npy')

  X = np.load(X_path)
  y = np.load(y_path)

  return X, y


def load_non_linear_dataset():

  """
  loads non linear large margin dataset

  Returns:
  X (2d  np.array): An array of size (n x d) 
  y (1d np.array): The array of labels of size n

  """

  X_path = join('..', 'datasets', 'X_non_linear.npy')
  y_path =  join('..', 'datasets', 'y_non_linear.npy')

  X = np.load(X_path)
  y = np.load(y_path)


  return X, y


def load_log_reg_dataset():

  """
  loads log reg dataset

  Returns:
  X (2d  np.array): An array of size (n x d) 
  y (1d np.array): The array of labels of size n

  """


  X_path = join('..', 'datasets', 'X_log_reg.npy')
  y_path =  join('..', 'datasets', 'y_log_reg.npy')

  X = np.load(X_path)
  y = np.load(y_path)


  return X, y




def plot_decision_boundary(X, y, model, title, resolution=0.02):
   
  """
  Visualizes the decision boundary for a 2D classification problem.

  Parameters:
  - X: Feature matrix (2D, shape: [n_samples, 2])
  - y: Target labels (1D, shape: [n_samples])
  - model: A trained classifier with a predict method
  - resolution: Resolution of the mesh grid (default is 0.02)
  """

  # create figure
  fig, ax = plt.subplots()

  # Define the mesh grid over the feature space
  x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
  y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
  xx, yy = np.meshgrid(np.arange(x_min, x_max, resolution), np.arange(y_min, y_max, resolution))

  # Predict the class labels for each point in the mesh grid
  Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
  Z = Z.reshape(xx.shape)

  cmap = plt.cm.RdYlBu
  norm = colors.BoundaryNorm(boundaries=np.arange(-0.5, np.max(y) + 1.5), ncolors=cmap.N)
  
  # Plot the decision boundary
  ax.contourf(xx, yy, Z, alpha=0.75, cmap=cmap)

  # Plot the points in the dataset
  scatter = ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k',norm=norm, cmap=cmap, s=50)

  # Add labels and title
  ax.set_xlabel('Feature 0')
  ax.set_ylabel('Feature 1')
  ax.set_title(title)

  # Generate class labels like "Class 0", "Class 1", ...
  unique_classes = np.unique(y).astype(int)
  class_labels = [f'Class {cls}' for cls in unique_classes]

  # Create custom legend with the class labels
  handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=cmap(norm(cls)), markersize=10) for cls in unique_classes]

  # Create the legend
  ax.legend(handles, class_labels, loc='best')

  return fig



def plot_dataset(X, y, title, xlabel='Feature 0', ylabel='Feature 1', legend=True):
   
  """
  Visualizes a dataset

  Parameters:
  - X: Feature matrix (2D, shape: [n_samples, 2])
  - y: Target labels (1D, shape: [n_samples])

  """

  # create figure
  fig, ax = plt.subplots()

  cmap = plt.cm.RdYlBu
  norm = colors.BoundaryNorm(boundaries=np.arange(-0.5, np.max(y) + 1.5), ncolors=cmap.N)
  
  # Plot the points in the dataset
  scatter = plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k',norm=norm, cmap=cmap, s=50)

  # Add labels and title
  ax.set_xlabel(xlabel)
  ax.set_ylabel(ylabel)
  ax.set_title(title)

  # Generate class labels like "Class 0", "Class 1", ...
  unique_classes = np.unique(y)
  class_labels = [f'Class {cls}' for cls in unique_classes]

  # Create custom legend with the class labels
  handles = [plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=cmap(norm(cls)), markersize=10) for cls in unique_classes]

  # Create the legend
  ax.legend(handles, class_labels, loc='best')

  return fig, ax


