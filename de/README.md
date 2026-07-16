# To Run:
`python de_tuning.py`
Take note of the directory you are in when running this script. (may have directory access issues)

# What is DE:
DE stands for Differential Evolution. 
Rather than configuring parameters youself for something, this algorithm uses an evolutionary approach to determine the best 
parameters.
Each configuration is considered a candidate solution in the search space, and two candidates can 'give birth' to a child 
based on mutation factors and crossover rate (referring to chromosome crossover).

# What this algorithm does
Every 'candidate' refers to a configuration of the classic UNET model, differing in (currently only) activation function,
base channels, and learning rate. 
To build on this algorithm, you can add more configurations to optimise (such as number of layers) but note that the 
more configurations you add, 
the more computationally expensive this algorithm will be.

This algorithm will return the best configuration found during runtime.
When you run this algorithm, instead of using the entire available dataset, you may want to use a small portion (e.g. 50 images) because it 
may be too computationally expensive to run it through the entire dataset.
The portion I used was pulled out from the entire dataset and put into `testing_images` directory

The training, validation, file processing etc. for this algorithm is copied and pasted from the original training and validation code (with minimal modifications). 
`root/train.py`, `BatchDataReader.py`, and the options directory.

NOTE: there may be file access errors because of changes between devices. (file access hardcoded) \
NOTE2: remember that you can modify the number of images trained/tested/validated in `base_options.py`