# To Run:
`python de_tuning.py`
Take note of the directory you are in when running this script. (may have directory access issues)

# What is DE:
DE stands for Differential Evolution. 
Rather than configuring parameters youself for something, this algorithm uses an evolutionary approach to determine the best 
parameters.
Each configuration is considered a candidate solution in the search space, and two candidates can 'give birth' to a child 
based on mutation factors and crossover rate (referring to chromosome crossover).

NOTE: there may be file access errors because of changes between devices. \
NOTE2: remember that you can modify the number of images trained/tested/validated in `base_options.py`