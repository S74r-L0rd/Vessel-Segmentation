# To Run:
`python de_tuning.py` \
Take note of the directory you are in when running this script. (may have directory access issues)

# What is DE:
DE stands for Differential Evolution. 
Rather than configuring parameters yourself for something, this algorithm uses an evolutionary approach to determine the best parameters.
Each configuration is considered a candidate solution in the search space, and two candidates can 'give birth' to a child 
based on mutation factors and crossover rate (referring to chromosome crossover).

The purpose of this algorithm is to optimise within a search space.
Another way to think of this is optimisation in a calculus sense of finding the global minimum/maximum, and optimisation problems in the calculus search space (such as finding the optimum area for a square etc). \
Some search spaces for optimisation are non-differentiable, and hence gradient methods (calculus) cannot find the global optima in these search spaces. 
DE is can be used to attempt to find the global optima in non-differentiable search spaces, such as the search space of every possible UNET configuration, via random initialisation, mutation, and crossover.

# What this algorithm does
Every 'candidate' refers to a configuration of the classic UNET model, differing (currently only) in activation function,
base channels, and learning rate. 
To build on this algorithm, you can add more configurations to optimise (such as number of layers) but note that the more configurations you add, the more computationally expensive this algorithm will be.

This algorithm will return the best configuration found during runtime.
When you run this algorithm, instead of using the entire available dataset, you may want to use a small portion (e.g. 50 images) because it may be too computationally expensive to run it through the entire dataset.
The portion I used was pulled out from the entire dataset and put into `testing_images` directory

The training, validation, file processing etc. for this algorithm is copied and pasted from the original training and validation code (with minimal modifications). 
`root/train.py`, `BatchDataReader.py`, and the options directory.

NOTE: there may be file access errors because of changes between devices. (file access hardcoded) \
NOTE2: remember that you can modify the number of images trained/tested/validated in `base_options.py`

# DE Tuning Parameters Explained

## CR (Crossover Rate)
In reproduction terms, crossover refers to the chromosome crossover between the parents when reproducing a child.
In the case of this algorithm, it refers to how much a UNET algorithm will inherit (mix) configurations from both of its UNET parents configurations.

## F (Mutation Factor)
In evolutionary terms, mutation refers to how much an individual's genomes change depending on external factors.
Similarly, the mutation in this algorithm refers to how randomly a "child's" configuration will differ from its "parents'" configurations.

## pop (Population Size)
The population size of this algorithm refers to how many initial 'candidate solutions' you want to initialise within the search space. 
Each individual in the population is a random UNET configuration.
This is also the population that 'parents' will be chosen from to form 'children'.

## How changing these values matter
Optimisation algorithms could potentially be stuck in local minima/maxima, and hence need help getting out of it. 
If the initial population are all very 'bad' UNET configurations, the 'children' formed from these configurations will also be very bad, and hence be stuck in a local optima. \
The purpose of the mutation factor allows some randomness to be introduced into the population to search a bigger area of the search space (more random configuration rather than just inheritance configurations).
However, if the randomness is a very high degree, the search may completely skip over the single configuration that is the most optimum.

If one 'parent' has a very good configuration, and another parent has a very 'bad' configuration, you may want the 'child' to inherit more of one 'parent' rather than a big mix of both parents. 
However, if both 'parents' are equally bad, then you may want the 'child' to have an equal mix of both 'parents'. \
This is how the crossover rate impacts the search.

Ideally, you want a big initial population to search as many configurations during the algorithm runtime as possible, but because in this implementation, every individual is a UNET model that is being trained, the bottleneck is the computation limits.

# My Suggestions
- Small number of training/testing/validating images according to computation limits
- Population size around 10
- Add more configurations to be optimised (potential examples)
    - Number of encoder/decoder layers
    - Sigmoid/Softmax
    - Skip connections
    - etc.
- Play around with:
    - Number of epochs
    - Max. iterations
- I implemented a random seed because we want to explore as many different configurations as possible
- You can test with a small number of images to figure out which configuration seems to be the best, and then pick out a few configurations to do a full training and testing to compare
