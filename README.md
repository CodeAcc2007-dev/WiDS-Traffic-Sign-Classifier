# Traffic Sign Classification — WiDS 5.0

**Personal study** · You may run and adapt my original work privately for learning. [Licence and third-party limits](LICENSE)

A 43-class convolutional neural network for the German Traffic Sign Recognition Benchmark (GTSRB), built as part of WiDS 5.0 at IIT Bombay. The repository also contains the earlier fuel-efficiency regression and handwritten-digit exercises.

## Recorded result

The saved output in [final-assignment.ipynb](final-assignment.ipynb) reports **97.70% test accuracy**. This replaces the previous README's unsupported 97.17% figure. It is the notebook's recorded run, not a newly rerun evaluation or a deployment guarantee.

The notebook resizes RGB images to 30 × 30, normalizes pixels to [0, 1], trains a two-block CNN with dropout and a 43-way softmax head, and evaluates against GTSRB's `Test.csv`. It trains for 15 epochs with batch size 64 and Adam/categorical cross-entropy.

## Open the final notebook

- [Repository notebook](final-assignment.ipynb)
- [Original Kaggle notebook](https://www.kaggle.com/code/codeacc/final-assignment)

The original notebook expects the dataset at `/kaggle/input/gtsrb-german-traffic-sign`. Add the GTSRB dataset in Kaggle, or change `data_dir` in the notebook to your authorized local dataset directory. It must contain `Train/0` through `Train/42`, the test images, and `Test.csv` with `ClassId` and `Path` columns.

The training cell writes `traffic_classifier.h5`; the exported weights are not included in this repository. Running all cells trains the model again. The original split does not fix a random seed, so another run need not reproduce the exact recorded accuracy.

## Earlier exercises

| Artifact | Topic |
|---|---|
| [Predicting Vehicle Fuel Efficiency.ipynb](Predicting%20Vehicle%20Fuel%20Efficiency.ipynb) | Regression and model evaluation |
| [The AI Eye for Handwritten Digits.ipynb](The%20AI%20Eye%20for%20Handwritten%20Digits.ipynb) | Digit recognition |
| [copy_of_linear_regression&neural_networks.py](copy_of_linear_regression%26neural_networks.py) | Linear regression and neural-network practice |

## Stack and scope

Python, TensorFlow/Keras, scikit-learn, NumPy, pandas, Matplotlib, Pillow, and OpenCV. The original hosted notebooks are the recorded execution environments; the repository does not supply a tested standalone environment lock.

This is an educational traffic-sign benchmark. It does not establish performance on road video, changing weather, motion blur, unseen sign classes, or a real autonomous-driving system.
